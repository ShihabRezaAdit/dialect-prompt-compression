# Extended tables

Generated tables that are not printed in the paper. Each is computed by `reproduce/make_tables.py` like the
paper's tables and belongs to the appendix named under it.

## protection-retention

**Rule-based protection raises AAE marker survival sharply, while random-word protection lowers it and lexicon-based protection changes it little.** Survival difference, AAE minus SAE, in percentage points with 95% confidence intervals.

Appendix: Marker protection.

```latex
\begin{tabular}{@{}lllll@{}}
\toprule
Compressor & no protection & rule-based & random-word & lexicon-based \\
\midrule
LLMLingua & +11.5 [+10.7, +12.3] & +38.2 [+37.2, +39.1] & +6.9 [+6.0, +7.7] & +12.7 [+11.9, +13.5] \\
LLMLingua-2 & \textminus{}8.1 [\textminus{}8.7, \textminus{}7.5] & +69.2 [+68.3, +70.1] & \textminus{}13.5 [\textminus{}14.2, \textminus{}12.8] & \textminus{}6.6 [\textminus{}7.3, \textminus{}6.0] \\
Selective Context & +21.0 [+20.3, +21.7] & +33.2 [+32.5, +33.9] & +16.7 [+15.9, +17.5] & +22.2 [+21.5, +22.9] \\
\bottomrule
\end{tabular}
```
