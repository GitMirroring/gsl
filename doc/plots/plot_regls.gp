#!/usr/bin/env gnuplot
#
# regularized least squares example (doc/examples/regls.c)
#
# data blocks of regls.txt:
#   0: lambda rnorm snorm kappa G logml on the lambda grid
#   1: the same at the four choices (L-curve, GCV, ML, discrepancy)
#   2: tau * delta
#   3: t, true signal, data, solutions of the four choices

set term pngcairo enh color size 1500,900 font ",11"
set out "../images/regls.png"
file = '../examples/regls.txt'

# colours of the four choices
c1 = "#d62728"
c2 = "#1f77b4"
c3 = "#2ca02c"
c4 = "#ff7f0e"

# lambda of choice k, and tau * delta
do for [k=0:3] {
  stats file index 1 every ::k::k using 1 nooutput
  eval sprintf("lam%d = STATS_max", k + 1)
}
stats file index 2 using 1 nooutput
td = STATS_max

set style line 1 lc rgb "black" lw 2
set style line 11 lc rgb c1 pt 7 ps 1.6
set style line 12 lc rgb c2 pt 5 ps 1.4
set style line 13 lc rgb c3 pt 9 ps 1.8
set style line 14 lc rgb c4 pt 13 ps 1.8

set format x "10^{%L}"
set grid

# the four choices as points on a curve given by column ycol
choices(ycol) = sprintf("file index 1 every ::0::0 using 1:%d w p ls 11 notitle, file index 1 every ::1::1 using 1:%d w p ls 12 notitle, file index 1 every ::2::2 using 1:%d w p ls 13 notitle, file index 1 every ::3::3 using 1:%d w p ls 14 notitle", ycol, ycol, ycol, ycol)

set multiplot layout 2,3

# (a) L-curve
set title "(a) L-curve"
set logscale xy
set format y "10^{%L}"
set xlabel "residual norm ||y - X x||"
set ylabel "solution norm ||L x||"
set xrange [0.1:4]
set yrange [1e-3:1e3]
set key top right
plot file index 0 using 2:3 w l ls 1 notitle, \
     file index 1 every ::0::0 using 2:3 w p ls 11 title "L-curve corner", \
     file index 1 every ::1::1 using 2:3 w p ls 12 title "GCV", \
     file index 1 every ::2::2 using 2:3 w p ls 13 title "ML", \
     file index 1 every ::3::3 using 2:3 w p ls 14 title "discrepancy"

# the lambda range where the curves change (the grid extends to the
# smallest singular value of the standard form)
set xlabel "{/Symbol l}"
set xrange [1e-3:1e4]
set yrange [*:*]
set format y "%g"
unset logscale y
unset key

# (b) curvature of the L-curve
set title "(b) curvature of the L-curve (maximum: corner)"
set ylabel "{/Symbol k}"
set arrow 1 from lam1, graph 0 to lam1, graph 1 nohead dt 2 lw 2 lc rgb c1
eval "plot file index 0 using 1:4 w l ls 1, " . choices(4)
unset arrow 1

# (c) GCV
set title "(c) GCV function (minimum)"
set ylabel "G({/Symbol l})"
set logscale y
set format y "10^{%L}"
set arrow 1 from lam2, graph 0 to lam2, graph 1 nohead dt 2 lw 2 lc rgb c2
eval "plot file index 0 using 1:5 w l ls 1, " . choices(5)
unset arrow 1

# (d) marginal likelihood
set title "(d) log marginal likelihood (maximum)"
set ylabel "log p(y | {/Symbol l})"
unset logscale y
set format y "%g"
set arrow 1 from lam3, graph 0 to lam3, graph 1 nohead dt 2 lw 2 lc rgb c3
eval "plot file index 0 using 1:6 w l ls 1, " . choices(6)
unset arrow 1

# (e) discrepancy principle
set title "(e) residual norm (equal to {/Symbol t}{/Symbol d}: discrepancy principle)"
set ylabel "||y - X x||"
set logscale y
set format y "10^{%L}"
set arrow 1 from lam4, graph 0 to lam4, graph 1 nohead dt 2 lw 2 lc rgb c4
set arrow 2 from graph 0, first td to graph 1, first td nohead dt 3 lw 2 lc rgb "gray40"
set label 1 "{/Symbol t}{/Symbol d}" at graph 0.03, first td offset 0,0.7 tc rgb "gray40"
eval "plot file index 0 using 1:2 w l ls 1, " . choices(2)
unset arrow 1
unset arrow 2
unset label 1

# (f) signals
set title "(f) signal, blurred noisy data and solutions"
unset logscale xy
set format x "%g"
set format y "%g"
set xlabel "t"
set ylabel ""
set xrange [0:1]
set yrange [-0.2:1.45]
set key top right maxrows 3 samplen 2
plot file index 3 using 1:3 w p pt 7 ps 0.4 lc rgb "gray60" title "data", \
     file index 3 using 1:2 w l lw 4 lc rgb "black" title "true signal", \
     file index 3 using 1:4 w l lw 1.5 lc rgb c1 title "L-curve", \
     file index 3 using 1:5 w l lw 1.5 lc rgb c2 title "GCV", \
     file index 3 using 1:6 w l lw 1.5 lc rgb c3 title "ML", \
     file index 3 using 1:7 w l lw 1.5 lc rgb c4 title "discrepancy"

unset multiplot
