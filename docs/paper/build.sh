#!/bin/sh
# paper.pdf from paper.md, with pandoc and xelatex. From anywhere: sh docs/paper/build.sh
set -e
cd "$(dirname "$0")"
title=$(sed -n '1s/^# //p' paper.md)
sed '1d' paper.md | pandoc -f markdown-implicit_figures -o paper.pdf --pdf-engine=xelatex \
    -M title="$title" -H header.tex -V geometry:margin=1in -V fontsize=10pt \
    -V colorlinks=true -V linkcolor=black -V urlcolor=blue
echo "wrote $(pwd)/paper.pdf"
