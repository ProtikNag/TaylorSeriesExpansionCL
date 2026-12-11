#!/bin/sh
# Split tnnls_main.pdf into the manuscript and the supplementary material for TNNLS submission.
# The split point is the label supp:start in tnnls_main.tex. Run after latexmk.
set -e
cd "$(dirname "$0")"
n=$(pdfinfo tnnls_main.pdf | awk '/^Pages:/{print $2}')
# Physical page of S1 = pages before it; find it from the text instead of the label (pages restart at S1).
main_pages=$(for p in $(seq 1 "$n"); do pdftotext -f "$p" -l "$p" tnnls_main.pdf - | grep -q 'Supplementary Material' && { echo $((p-1)); break; }; done)
tmp=$(mktemp -d)
pdfseparate tnnls_main.pdf "$tmp/p%03d.pdf"
pdfunite $(ls "$tmp"/p*.pdf | head -n "$main_pages") tnnls_manuscript.pdf 2>/dev/null
pdfunite $(ls "$tmp"/p*.pdf | tail -n +"$((main_pages+1))") tnnls_supplementary.pdf 2>/dev/null
rm -r "$tmp"
echo "manuscript: $main_pages pages; supplementary: $((n-main_pages)) pages"
