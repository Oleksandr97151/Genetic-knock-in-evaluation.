"""
Core sequence analysis module for CRISPR knock-in Sanger sequencing evaluation.
"""

from Bio.Align import PairwiseAligner
from dataclasses import dataclass, field
from typing import Optional
import re


# ── Helpers ──────────────────────────────────────────────────────────────────

COMPLEMENT = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def clean_sequence(seq: str) -> str:
    """Strip whitespace, digits, FASTA headers; uppercase."""
    seq = re.sub(r">.*", "", seq)
    seq = re.sub(r"[^A-Za-z]", "", seq)
    return seq.upper().replace("U", "T")


def reverse_complement(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class GuideResult:
    found: bool
    strand: str = ""
    grna_start: int = 0       # 0-based in reference
    grna_end: int = 0
    pam: str = ""
    cut_site: int = 0         # 0-based in reference
    note: str = ""


@dataclass
class AlignmentResult:
    ref_aligned: str
    sanger_aligned: str
    score: float
    # ref position k  → alignment column ref_to_aln[k]
    ref_to_aln: list = field(default_factory=list)
    # alignment column i → ref position (None if ref has gap there)
    aln_to_ref: list = field(default_factory=list)
    # sanger position k  → alignment column san_to_aln[k]
    san_to_aln: list = field(default_factory=list)
    # alignment column i → sanger position (None if sanger has gap there)
    aln_to_san: list = field(default_factory=list)


@dataclass
class IndelEvent:
    aln_position: int
    ref_position: int
    type: str                  # "insertion" | "deletion" | "substitution"
    length: int
    sequence: str              # bases involved


@dataclass
class KnockInResult:
    found: bool
    sanger_start: int = 0     # 0-based in raw Sanger sequence
    sanger_end: int = 0
    match_length: int = 0
    mismatches: int = 0
    is_rc: bool = False
    note: str = ""


@dataclass
class FullAnalysis:
    guide: GuideResult
    alignment: AlignmentResult
    indels: list
    knock_in: KnockInResult
    primer_position: Optional[int] = None   # 0-based in reference
    primer_end: Optional[int] = None


# ── Alignment ─────────────────────────────────────────────────────────────────

def _build_gapped_seqs(alignment, target_seq: str, query_seq: str) -> tuple[str, str]:
    """
    Reconstruct gapped alignment strings from BioPython PairwiseAlignment.aligned blocks.
    alignment.aligned[0] = target (ref) block intervals [[start,end],...]
    alignment.aligned[1] = query (sanger) block intervals [[start,end],...]
    Between consecutive blocks, any unaligned region becomes gaps in the other sequence.
    """
    target_blocks = alignment.aligned[0]
    query_blocks  = alignment.aligned[1]

    ref_aln = ""
    san_aln = ""
    prev_t = 0
    prev_q = 0

    for (t_s, t_e), (q_s, q_e) in zip(target_blocks, query_blocks):
        t_gap = t_s - prev_t   # unaligned target region → deletion in sanger
        q_gap = q_s - prev_q   # unaligned query region  → insertion in sanger

        if t_gap > 0:
            ref_aln += target_seq[prev_t:t_s]
            san_aln += "-" * t_gap
        if q_gap > 0:
            ref_aln += "-" * q_gap
            san_aln += query_seq[prev_q:q_s]

        # Aligned block (may contain mismatches but no gaps within a block)
        ref_aln += target_seq[t_s:t_e]
        san_aln += query_seq[q_s:q_e]
        prev_t, prev_q = t_e, q_e

    # Trailing unaligned tails
    if prev_t < len(target_seq):
        ref_aln += target_seq[prev_t:]
        san_aln += "-" * (len(target_seq) - prev_t)
    if prev_q < len(query_seq):
        ref_aln += "-" * (len(query_seq) - prev_q)
        san_aln += query_seq[prev_q:]

    return ref_aln, san_aln


def align_sequences(reference: str, sanger: str) -> AlignmentResult:
    """Global pairwise alignment of reference vs Sanger sequence."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -6
    aligner.extend_gap_score = -0.5

    alignments = list(aligner.align(reference, sanger))
    if not alignments:
        raise ValueError("No alignment found between reference and Sanger sequence.")

    best = alignments[0]
    ref_aln, sanger_aln = _build_gapped_seqs(best, reference, sanger)

    # Build bidirectional position maps
    ref_to_aln: list = []
    san_to_aln: list = []
    aln_to_ref: list = []
    aln_to_san: list = []
    ref_pos = 0
    san_pos = 0

    for i, (r, s) in enumerate(zip(ref_aln, sanger_aln)):
        aln_to_ref.append(ref_pos if r != "-" else None)
        aln_to_san.append(san_pos if s != "-" else None)
        if r != "-":
            ref_to_aln.append(i)
            ref_pos += 1
        if s != "-":
            san_to_aln.append(i)
            san_pos += 1

    return AlignmentResult(
        ref_aligned=ref_aln,
        sanger_aligned=sanger_aln,
        score=best.score,
        ref_to_aln=ref_to_aln,
        aln_to_ref=aln_to_ref,
        san_to_aln=san_to_aln,
        aln_to_san=aln_to_san,
    )


# ── gRNA / cut-site ───────────────────────────────────────────────────────────

def find_grna_cut_site(reference: str, grna: str) -> GuideResult:
    """
    Locate gRNA in reference and compute SpCas9 cut site.
    Cut is between bases 17 and 18 of the protospacer (3 bp upstream of PAM).
    """
    ref = reference

    # Forward strand: gRNA + NGG PAM
    for m in re.finditer(re.escape(grna), ref):
        pam_start = m.end()
        if pam_start + 2 < len(ref):
            pam = ref[pam_start:pam_start + 3]
            if re.match(r"[ACGT]GG", pam):
                cut = m.start() + len(grna) - 3
                return GuideResult(
                    found=True, strand="+",
                    grna_start=m.start(), grna_end=m.end(),
                    pam=pam, cut_site=cut,
                    note=f"Forward strand, PAM={pam} at ref[{pam_start}:{pam_start+3}]"
                )

    # Reverse strand
    rc_ref = reverse_complement(ref)
    ref_len = len(ref)
    for m in re.finditer(re.escape(grna), rc_ref):
        pam_start = m.end()
        if pam_start + 2 < len(rc_ref):
            pam = rc_ref[pam_start:pam_start + 3]
            if re.match(r"[ACGT]GG", pam):
                grna_start_fwd = ref_len - m.end()
                grna_end_fwd   = ref_len - m.start()
                cut_rc  = m.start() + len(grna) - 3
                cut_fwd = ref_len - cut_rc
                return GuideResult(
                    found=True, strand="-",
                    grna_start=grna_start_fwd, grna_end=grna_end_fwd,
                    pam=reverse_complement(pam), cut_site=cut_fwd,
                    note=f"Reverse strand, PAM={pam}"
                )

    # gRNA found but no PAM
    for m in re.finditer(re.escape(grna), ref):
        cut = m.start() + len(grna) - 3
        return GuideResult(
            found=True, strand="+",
            grna_start=m.start(), grna_end=m.end(),
            pam="(none detected)", cut_site=cut,
            note="gRNA found but no NGG PAM adjacent. Cut site estimated."
        )

    return GuideResult(found=False, note="gRNA not found in reference on either strand.")


# ── Indel detection ───────────────────────────────────────────────────────────

def detect_indels(aln: AlignmentResult,
                  window: int = 50,
                  cut_site_ref: Optional[int] = None) -> list:
    """Collect insertions, deletions, and substitutions near the cut site."""
    ref_aln    = aln.ref_aligned
    sanger_aln = aln.sanger_aligned
    events = []

    i = 0
    while i < len(ref_aln):
        r = ref_aln[i]
        s = sanger_aln[i]

        if r == "-":
            # Insertion in Sanger
            j, ins_seq = i, ""
            while j < len(ref_aln) and ref_aln[j] == "-":
                ins_seq += sanger_aln[j]
                j += 1
            ref_pos = (aln.aln_to_ref[i] or
                       ((aln.aln_to_ref[i - 1] or 0) + 1 if i > 0 else 0))
            events.append(IndelEvent(i, ref_pos, "insertion", len(ins_seq), ins_seq))
            i = j

        elif s == "-":
            # Deletion in Sanger
            j, del_seq = i, ""
            while j < len(ref_aln) and sanger_aln[j] == "-":
                del_seq += ref_aln[j]
                j += 1
            ref_pos = aln.aln_to_ref[i] if aln.aln_to_ref[i] is not None else i
            events.append(IndelEvent(i, ref_pos, "deletion", len(del_seq), del_seq))
            i = j

        else:
            if r != s:
                ref_pos = aln.aln_to_ref[i] if aln.aln_to_ref[i] is not None else i
                events.append(IndelEvent(i, ref_pos, "substitution", 1, f"{r}→{s}"))
            i += 1

    if cut_site_ref is not None:
        events = [e for e in events if abs(e.ref_position - cut_site_ref) <= window]

    return events


# ── Fuzzy knock-in detection ──────────────────────────────────────────────────

def find_knock_in_fuzzy(sanger: str, knock_in: str,
                        max_mismatches: int = 3) -> KnockInResult:
    """
    Sliding-window search for knock-in sequence with mismatch tolerance.
    Tries full length first, progressively shortens anchor to minimum 20 bp.
    Also searches the reverse complement.
    """
    if not knock_in or not sanger:
        return KnockInResult(found=False, note="Empty sequence provided.")

    best: dict = {"pos": -1, "mm": max_mismatches + 1,
                  "end": -1, "rc": False}

    def _scan(query: str, source: str, rc: bool):
        q = len(query)
        for start in range(len(source) - q + 1):
            mm = sum(a != b for a, b in zip(source[start:start + q], query))
            if mm <= max_mismatches and mm < best["mm"]:
                best.update({"pos": start, "mm": mm,
                             "end": start + q, "rc": rc})

    _scan(knock_in, sanger, rc=False)

    # If not found or too many mismatches, try shorter anchors
    if best["pos"] < 0:
        for anchor_len in range(len(knock_in) - 1, 19, -1):
            _scan(knock_in[:anchor_len], sanger, rc=False)
            if best["pos"] >= 0:
                break

    # Try reverse complement
    rc_ki = reverse_complement(knock_in)
    _scan(rc_ki, sanger, rc=True)
    if best["pos"] < 0:
        for anchor_len in range(len(rc_ki) - 1, 19, -1):
            _scan(rc_ki[:anchor_len], sanger, rc=True)
            if best["pos"] >= 0:
                break

    if best["pos"] >= 0:
        rc_note = " (rev. comp.)" if best["rc"] else ""
        return KnockInResult(
            found=True,
            sanger_start=best["pos"],
            sanger_end=best["end"],
            match_length=best["end"] - best["pos"],
            mismatches=best["mm"],
            is_rc=best["rc"],
            note=f"Matched at Sanger bp {best['pos']}–{best['end']}{rc_note}, "
                 f"{best['mm']} mismatch(es)"
        )

    return KnockInResult(
        found=False,
        note=f"Knock-in not detected (max mismatches allowed: {max_mismatches})."
    )


# ── Primer location ───────────────────────────────────────────────────────────

def find_primer(reference: str, primer: str) -> tuple[Optional[int], Optional[int]]:
    """Return (start, end) 0-based of primer in reference, or (None, None)."""
    p = clean_sequence(primer)
    pos = reference.find(p)
    if pos != -1:
        return pos, pos + len(p)
    pos = reference.find(reverse_complement(p))
    if pos != -1:
        return pos, pos + len(p)
    return None, None


# ── Master analysis ───────────────────────────────────────────────────────────

def run_full_analysis(reference: str, sanger: str, knock_in_seq: str,
                      grna: str, primer: str,
                      max_mismatches: int = 3) -> FullAnalysis:
    reference = clean_sequence(reference)
    sanger    = clean_sequence(sanger)
    ki        = clean_sequence(knock_in_seq)
    grna      = clean_sequence(grna)
    primer    = clean_sequence(primer)

    guide      = find_grna_cut_site(reference, grna)
    aln        = align_sequences(reference, sanger)
    indels     = detect_indels(aln,
                               cut_site_ref=guide.cut_site if guide.found else None)
    ki_res     = find_knock_in_fuzzy(sanger, ki, max_mismatches=max_mismatches)
    p_start, p_end = find_primer(reference, primer)

    return FullAnalysis(
        guide=guide,
        alignment=aln,
        indels=indels,
        knock_in=ki_res,
        primer_position=p_start,
        primer_end=p_end,
    )
