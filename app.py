"""
Sanger Sequencing CRISPR Knock-In Analyzer
Benchling-style base-level alignment with full annotation tracks.
"""

import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sequence_analysis import run_full_analysis, clean_sequence, FullAnalysis
from visualization import plot_benchling_alignment, plot_sequence_map

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CRISPR Knock-In Analyzer",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 CRISPR Knock-In Sanger Sequencing Analyzer")
st.caption(
    "Paste sequences → align reference to Sanger result → locate cut site, "
    "indels and knock-in boundary — Benchling-style base-level view."
)

# ── Demo sequences ────────────────────────────────────────────────────────────
DEMO = {
    "reference": (
        "ATGGCTAGCATGACTGGTGGACAGCAAATGGGTCGCGGATCCGAATTCGAGCTCGGTACCCGGGGATCCTCTAGAGT"
        "CGACCTGCAGGCATGCAAGCTTGGCGTAATCATGGTCATAGCTGTTTCCTGTGTGAAATTGTTATCCGCTCACAAT"
        "TCCACACAACATACGAGCCGGAAGCATAAAGTGTAAAGCCTGGGGTGCCTAATGAGTGAGCTAACTCACATTAATTG"
    ),
    "sanger": (
        "ATGGCTAGCATGACTGGTGGACAGCAAATGGGTCGCGGATCCGAATTCGAGCTCGGTACCCGGGGATCCTCTAGAGT"
        "CGACCTGCAGG"
        "AAACCCTTGTTTGGGTTTTTT"
        "CATGCAAGCTTGGCGTAATCATGGTCATAGCTGTTTCCTGTGTGAAATTGTTATCCGCTCACAAT"
        "TCCACACAACATACGAGCCGGAAGCATAAAGTGTAAAGCCTGGGGTGCCTAATGAGTGAGCTAACTCACATTAATTG"
    ),
    "knock_in":  "AAACCCTTGTTTGGGTTTTTT",
    "grna":      "CTGCAGGCATGCAAGCTTGGC",
    "primer":    "ATGGCTAGCATGACTGGTGG",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Input Sequences")
    st.caption(
        "Paste plain DNA (ACGT), FASTA, or numbered sequences — "
        "they are cleaned automatically."
    )

    reference = st.text_area("Reference (no knock-in)",         height=110,
                              placeholder="ATGCGT…")
    sanger    = st.text_area("Sanger sequencing result",        height=110,
                              placeholder="ATGCGT…")
    knock_in  = st.text_area("Expected knock-in sequence",      height=85,
                              placeholder="ATGCGT…")
    grna      = st.text_area("CRISPR guide sequence (20 nt)",   height=70,
                              placeholder="Spacer without PAM")
    primer    = st.text_area("Sanger sequencing primer",        height=70,
                              placeholder="Primer used for Sanger")

    st.divider()
    st.subheader("Analysis options")
    max_mm = st.slider(
        "Max mismatches for knock-in matching", 0, 8, 3,
        help="Allow up to N base mismatches when searching for your knock-in "
             "in the Sanger read. Useful for noisy sequencing or SNPs."
    )
    indel_window = st.slider(
        "Indel search window around cut site (bp)", 10, 200, 50,
        help="Only report indels within this distance of the predicted cut site."
    )

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        analyze_btn = st.button("▶ Analyze", type="primary",
                                use_container_width=True)
    with col_b:
        if st.button("Load demo", use_container_width=True):
            st.session_state["demo"] = True

# ── Fill demo ─────────────────────────────────────────────────────────────────
if st.session_state.get("demo"):
    reference = DEMO["reference"]
    sanger    = DEMO["sanger"]
    knock_in  = DEMO["knock_in"]
    grna      = DEMO["grna"]
    primer    = DEMO["primer"]
    st.session_state["demo"] = False
    st.rerun()

# ── Run analysis ──────────────────────────────────────────────────────────────

def _run(reference, sanger, knock_in, grna, primer,
         max_mm, indel_window) -> FullAnalysis | None:
    for label, seq in [("Reference", reference), ("Sanger", sanger),
                       ("Knock-in", knock_in),   ("gRNA", grna),
                       ("Primer",   primer)]:
        if not seq or not seq.strip():
            st.error(f"Please provide the {label} sequence.")
            return None
    try:
        return run_full_analysis(reference, sanger, knock_in, grna, primer,
                                 max_mismatches=max_mm)
    except Exception as e:
        st.error(f"Analysis error: {e}")
        return None


# ── Helpers: map positions to alignment columns ───────────────────────────────

def _ref_aln(result: FullAnalysis, ref_pos: int | None) -> int | None:
    if ref_pos is None:
        return None
    rta = result.alignment.ref_to_aln
    if 0 <= ref_pos < len(rta):
        return rta[ref_pos]
    return None


def _san_aln(result: FullAnalysis, san_pos: int | None) -> int | None:
    if san_pos is None:
        return None
    sta = result.alignment.san_to_aln
    if 0 <= san_pos < len(sta):
        return sta[san_pos]
    return None


# ── Main ──────────────────────────────────────────────────────────────────────

if analyze_btn:
    result = _run(reference, sanger, knock_in, grna, primer, max_mm, indel_window)

    if result:
        guide  = result.guide
        aln    = result.alignment
        ki     = result.knock_in
        indels = result.indels

        # ── Convert positions to alignment columns ────────────────────────────
        cut_aln = _ref_aln(result, guide.cut_site) if guide.found else None

        grna_aln_start = _ref_aln(result, guide.grna_start) if guide.found else None
        grna_aln_end   = (_ref_aln(result, guide.grna_end - 1) + 1
                          if guide.found and guide.grna_end > 0 else None)

        primer_aln_start = _ref_aln(result, result.primer_position)
        primer_aln_end   = (_ref_aln(result, result.primer_end - 1) + 1
                            if result.primer_end else None)

        ki_aln_start = _san_aln(result, ki.sanger_start) if ki.found else None
        ki_aln_end   = (_san_aln(result, ki.sanger_end - 1) + 1
                        if ki.found and ki.sanger_end > 0 else None)

        indel_aln_set = {e.aln_position for e in indels}

        # ── Summary cards ─────────────────────────────────────────────────────
        st.subheader("Summary")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            if guide.found:
                st.metric("Cut site (ref bp)", guide.cut_site)
                st.caption(f"Strand {guide.strand}  ·  PAM: {guide.pam}")
            else:
                st.metric("Cut site", "Not found")
                st.caption(guide.note)

        with c2:
            st.metric("Indels / mismatches", len(indels))
            if indels:
                from collections import Counter
                cnts = Counter(e.type for e in indels)
                st.caption(" · ".join(f"{v} {k}" for k, v in cnts.items()))

        with c3:
            if ki.found:
                label = f"Sanger bp {ki.sanger_start}"
                st.metric("Knock-in starts at", label)
                mm_str = f"{ki.mismatches} mismatch(es)" if ki.mismatches else "exact match"
                st.caption(f"{mm_str}{' · RC' if ki.is_rc else ''}")
            else:
                st.metric("Knock-in", "Not detected")
                st.caption(ki.note)

        with c4:
            if result.primer_position is not None:
                st.metric("Primer in ref at bp", result.primer_position)
            else:
                st.metric("Primer", "Not found in ref")

        st.divider()

        # ── Sequence map (linear overview) ────────────────────────────────────
        st.subheader("Sequence Map")
        ref_clean = clean_sequence(reference)
        san_clean = clean_sequence(sanger)

        map_fig = plot_sequence_map(
            ref_len    = len(ref_clean),
            sanger_len = len(san_clean),
            guide      = guide,
            indels     = indels,
            ki         = ki,
            primer_pos = result.primer_position,
            primer_end = result.primer_end,
        )
        st.pyplot(map_fig, use_container_width=True)
        plt.close(map_fig)

        st.divider()

        # ── Benchling-style alignment ─────────────────────────────────────────
        st.subheader("Base-Level Alignment")
        st.caption(
            "Each base is coloured by identity (A/T/G/C). "
            "Yellow = cut site · Red tint = indel/mismatch · "
            "Green tint = knock-in region. "
            "Annotation arrows show gRNA, Primer (above ref) and Knock-in (below Sanger)."
        )

        aln_fig = plot_benchling_alignment(
            aln.ref_aligned,
            aln.sanger_aligned,
            cut_aln_pos      = cut_aln,
            ki_aln_start     = ki_aln_start,
            ki_aln_end       = ki_aln_end,
            indel_aln_positions = indel_aln_set,
            grna_aln_start   = grna_aln_start,
            grna_aln_end     = grna_aln_end,
            grna_strand      = guide.strand if guide.found else "+",
            primer_aln_start = primer_aln_start,
            primer_aln_end   = primer_aln_end,
            title            = "Reference ↔ Sanger Alignment",
        )
        st.pyplot(aln_fig, use_container_width=True)
        plt.close(aln_fig)

        st.divider()

        # ── Indel table ───────────────────────────────────────────────────────
        st.subheader(f"Events near cut site (±{indel_window} bp)")
        if indels:
            df = pd.DataFrame([{
                "Type":          e.type,
                "Ref position":  e.ref_position,
                "Aln column":    e.aln_position,
                "Length (bp)":   e.length,
                "Sequence":      e.sequence,
            } for e in indels])
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No indels/mismatches detected near the cut site.")

        # ── Knock-in details ──────────────────────────────────────────────────
        st.subheader("Knock-in annotation")
        if ki.found:
            st.success(ki.note)
            ki_ctx = san_clean[max(0, ki.sanger_start - 10):ki.sanger_end + 20]
            pre    = min(10, ki.sanger_start)
            st.code(
                f"Context around knock-in (Sanger bp "
                f"{max(0, ki.sanger_start-10)}–{ki.sanger_end+20}):\n\n"
                f"{ki_ctx[:pre]}[{ki_ctx[pre:pre+ki.match_length]}]{ki_ctx[pre+ki.match_length:]}",
                language=None,
            )
        else:
            st.warning(ki.note)

        # ── gRNA / cut-site details ───────────────────────────────────────────
        with st.expander("gRNA & cut-site details"):
            if guide.found:
                st.json({
                    "strand":          guide.strand,
                    "gRNA start (ref)":guide.grna_start,
                    "gRNA end (ref)":  guide.grna_end,
                    "PAM":             guide.pam,
                    "cut site (ref)":  guide.cut_site,
                    "note":            guide.note,
                })
                cs = guide.cut_site
                ctx_s = max(0, cs - 12)
                ctx_e = min(len(ref_clean), cs + 15)
                ctx   = ref_clean[ctx_s:ctx_e]
                arrow = " " * (cs - ctx_s) + "^ cut"
                st.code(f"Reference context (±12 bp):\n{ctx}\n{arrow}", language=None)
            else:
                st.warning(guide.note)

        # ── Raw stats ─────────────────────────────────────────────────────────
        with st.expander("Alignment statistics"):
            st.write({
                "Reference length":  f"{len(ref_clean)} bp",
                "Sanger length":     f"{len(san_clean)} bp",
                "Alignment length":  f"{len(aln.ref_aligned)} columns",
                "Alignment score":   f"{aln.score:.1f}",
            })

else:
    # ── Welcome screen ────────────────────────────────────────────────────────
    st.info(
        "Enter sequences in the **sidebar** and click **▶ Analyze**, "
        "or click **Load demo** to try an example."
    )

    with st.expander("How to use"):
        st.markdown("""
### Required inputs

| Field | What to paste |
|-------|---------------|
| **Reference** | Genomic DNA around your locus *without* knock-in |
| **Sanger result** | Raw sequence from your experiment |
| **Knock-in sequence** | The donor / insert you cloned in |
| **gRNA** | The 20-nt spacer of your sgRNA (**without PAM**) |
| **Primer** | The sequencing primer used (helps orient the map) |

### Outputs

1. **Sequence Map** – linear overview of both sequences with annotated features.
2. **Base-Level Alignment** – Benchling-style row-by-row view:
   - Bases coloured by identity (A green, T red, G orange, C blue)
   - **gRNA** and **Primer** shown as arrows above the reference track
   - **Knock-in** shown as an arrow below the Sanger track
   - **Cut site** marked with ✂ and yellow highlight
   - Mismatches / indels shown in red
3. **Events table** – all indels/mismatches within the window around the cut site.
4. **Knock-in annotation** – exact position and mismatch count.

### Mismatch tolerance
Use the slider to allow 1–8 mismatches when detecting the knock-in.
This handles sequencing errors, SNPs, or partial integrations.
        """)
