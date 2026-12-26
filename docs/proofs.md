# Proofs of the propositions in Appendix B

The statements, definitions and equation numbers are those of Appendix B of the paper; equation numbers in parentheses refer to that appendix.

## Proof of Proposition 1 (Random deletion is marker-neutral in expectation)

Each index is kept with probability $\Pr(j\in K)=\binom{n-1}{k-1}\big/\binom{n}{k}=k/n$, and each pair $j\neq l$ with $\Pr(j,l\in K)=\binom{n-2}{k-2}\big/\binom{n}{k}=\frac{k(k-1)}{n(n-1)}$. With $X=|B\cap K|=\sum_{j\in B}\mathbb{1}[j\in K]$, linearity gives $\mathbb{E}X=bk/n$. For the variance,
$$
\begin{aligned}
\operatorname{Var}X&=b\,\frac{k}{n}\Bigl(1-\frac{k}{n}\Bigr)\\
&\quad+b(b-1)\Bigl[\frac{k(k-1)}{n(n-1)}-\frac{k^{2}}{n^{2}}\Bigr]\\
&=\frac{b\,k(n-k)}{n^{2}}-\frac{b(b-1)\,k(n-k)}{n^{2}(n-1)}\\
&=\frac{b\,k(n-k)(n-b)}{n^{2}(n-1)},
\end{aligned}
$$
and dividing by $b^{2}$ gives (2). Applying the mean to $B=A_o$ in the AAE text and $B=S_o$ in the SAE text gives $\mathbb{E}[s_A(o)-s_S(o)]=\hat\rho^{A}_p-\hat\rho^{S}_p$ for every span, and averaging over $o\in O_p$ gives (3).

## Proof of Proposition 2 (Random deletion and answer spans)

The keep sets that contain $G$ are $G$ together with any $k-m$ of the remaining $n-m$ indices, so there are $\binom{n-m}{k-m}$ of them out of $\binom{n}{k}$. Expanding both binomial coefficients and canceling $(n-k)!$ gives
$$
\frac{\binom{n-m}{k-m}}{\binom{n}{k}}=\frac{(n-m)!\,k!}{(k-m)!\,n!}=\prod_{j=0}^{m-1}\frac{k-j}{n-j}.
$$
Each factor satisfies $\frac{k-j}{n-j}\leq\frac{k}{n}$, since $n(k-j)-k(n-j)=-j(n-k)\leq0$, which gives the bound. With $k=\rho n$, the factor $\frac{\rho n-j}{n-j}=\rho-\frac{j(1-\rho)}{n-j}$ lies in $[0,\rho]$. It equals $\rho$ for $j=0$ and increases strictly with $n$ for $j\geq1$, so the product rises strictly with $n$ when $m\geq2$ and equals $\rho$ when $m=1$. Adding a factor for one more word, $\frac{k-m}{n-m}$, multiplies the product by a number in $(0,1)$ while $m<k$, and by $0$ when $m=k$.

## Proof of Proposition 3 (Exact decomposition of the flip difference)

Exact match is a function of the normalized answer, so $y(c)=y(u)$ implies $E(c)=E(u)$; contrapositively, $E(u)\neq E(c)$ implies $f=1$. Splitting $f$ over the four values of $(E(u),E(c))$, the two discordant cells therefore contribute $E(u)(1-E(c))$ and $(1-E(u))E(c)$ without the factor $f$, and the two concordant cells keep it, which is (5). The identity is linear, so it survives taking AAE minus SAE and averaging over questions.

## Proof of Proposition 4 (What moves the gap)

Since $E(c)-E(u)=(1-E(u))E(c)-E(u)(1-E(c))=\text{WR}-\text{RW}$ for each variety,
$$
\begin{aligned}
&g^{\text{EM}}_i(c)-g^{\text{EM}}_i(u)\\
&\ =\bigl[E^{S}_i(c)-E^{S}_i(u)\bigr]-\bigl[E^{A}_i(c)-E^{A}_i(u)\bigr]\\
&\ =(\text{RW}^{A}_i-\text{RW}^{S}_i)-(\text{WR}^{A}_i-\text{WR}^{S}_i),
\end{aligned}
$$
and averaging gives (6). For F1, the score is computed on the normalized answer, so $f^{V}_i=0$ implies $F^{V}_i(c)=F^{V}_i(u)$, and $F\in[0,1]$ gives $|F^{V}_i(c)-F^{V}_i(u)|\leq1$ otherwise; hence $F^{V}_i(c)-F^{V}_i(u)=f^{V}_i\,(F^{V}_i(c)-F^{V}_i(u))$. Substituting into $g_i(c)-g_i(u)=[F^{S}_i(c)-F^{S}_i(u)]-[F^{A}_i(c)-F^{A}_i(u)]$ and averaging gives (7), and the triangle inequality with $|F^{V}_i(u)-F^{V}_i(c)|\leq1$ gives (8).

## Proof of Corollary 1 (Flips and gap are different quantities)

Not sufficient: if every extra AAE flip is wrong to another wrong answer with the same F1, then $\Delta_{\text{flip}}=\Delta_{\text{WW}}>0$ while every summand in (7) is unchanged, so $\Delta_{\text{gap}}=0$. Not necessary: if both varieties flip equally often but the AAE flips are right to wrong and the SAE flips wrong to right, then $\Delta_{\text{flip}}=0$ while $\Delta_{\text{gap}}^{\text{EM}}=\Delta_{\text{RW}}-\Delta_{\text{WR}}>0$ by (6).
