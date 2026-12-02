# Hypernetwork+ public scientific record

**Public edition 1.0 · Campaign closed 2 December 2026**

| Report | PDF | Editable source |
|---|---|---|
| Scientific closure report | [PDF](scientific_closure_report.pdf) | [LaTeX](scientific_closure_report.tex) |
| Executive summary | [PDF](executive_summary.pdf) | [LaTeX](executive_summary.tex) |

These public editions preserve the numerical results, original scientific formulation and closure decision. The original private editions remain unchanged. Public evidence links target the `v1.0.0` release; references to withheld original conversation exports are printed as private-archive sources rather than broken links. The internal publication viability assessment is not distributed. The public editions are technical reports, not peer-reviewed publications.

The [public release manifest](../release/manifest.json) documents the source archive commit, original experimental provenance, retained files and exclusions. The [reproduction guide](../release/REPRODUCIBILITY.md) describes what can and cannot be reproduced from this subset. The original report contents are not independently re-executed GPU experiments.

## Verify or rebuild

```bash
(cd docs/closure && sha256sum -c SHA256SUMS)
```

The two `.tex` files share `closure_style.tex`. To rebuild using a standard TeX Live installation with `latexmk`, Latin Modern, AMS maths, geometry, booktabs, tabularx, microtype, enumitem, fancyhdr, xcolor and hyperref:

```bash
cd docs/closure
mkdir -p /tmp/hypernetworkplus-public-latex
for name in scientific_closure_report executive_summary; do
  latexmk -pdf -interaction=nonstopmode -halt-on-error \
    -outdir=/tmp/hypernetworkplus-public-latex "$name.tex" || exit 1
done
```

The distributed PDFs are already compiled. Do not overwrite the pinned release; publish changes as a new version with updated checksums and manifest. PDF bytes may differ across TeX Live versions. The original reports and private Git tags remain preserved separately.
