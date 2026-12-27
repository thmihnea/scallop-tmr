# latexmk settings for report.tex.
# VS Code (LaTeX Workshop) runs latexmk on every save; in a terminal, run `latexmk`.
#   latexmk -c    removes the auxiliary files, keeping report.pdf

$pdf_mode = 1;                    # build the PDF with pdflatex
@default_files = ('report.tex');
$aux_dir = 'build';               # .aux, .log, .bbl, ... go in build/
$out_dir = '.';                   # report.pdf and report.synctex.gz stay next to report.tex
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$bibtex_use = 2;                  # run bibtex when needed; cleaning also removes the .bbl
