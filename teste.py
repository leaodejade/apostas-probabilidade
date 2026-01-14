"""
Apostas +EV — Pipeline completo (Passos 1–10)
- Line shopping multi-casas (🏆 melhor odd), implied, no-vig, arbitragem
- Modelos: Poisson + Dixon–Coles (ρ), Skellam via grade, Markov “forma” (W/D/L)
- Monte Carlo (>=100k) com erro-padrão e IC95%
- Calibração (Platt / Isotonic)
- Integração Clássico + ML + Difuso (0.4/0.4/0.2) + sensibilidade
- Prob final, fair, edge, EV, odd mínima
- Kelly fracionado + controle de risco básico
- Microestrutura: CLV simples
- Hedge/arbitragem (se houver)
- Validação: backtest básico (ROI, acerto, CLV) e stress tests

Requisitos:
pip install numpy pandas scipy scikit-learn

Uso rápido:
1) Preencha 'odds_by_book' com odds de cada casa
2) Ajuste lambdas (lam_h, lam_a) e rho (ou estime com histórico)
3) Rode main_demo() ou use analyze_event(...)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import math
import numpy as np
import pandas as pd

from scipy.stats import poisson
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


# =========================================================
# CONFIG
# =========================================================

BOOKS = [
    "Bet365","Betano","Pinnacle","Superbet","Sportingbet",
    "Betnacional","KTO","F12","Esportes da Sorte","Novibet"
]


# =========================================================
# PASSO 1 — Coleta/normalização/comparação (multi-casas)
# =========================================================

def implied_prob(odd: float) -> float:
    if odd <= 1.0:
        raise ValueError("Odd deve ser > 1.0")
    return 1.0 / odd

def to_line_df(odds_by_book: Dict[str, Dict[str, float]], outcomes: List[str]) -> pd.DataFrame:
    """
    odds_by_book:
      {
        "Bet365": {"H":2.10,"D":3.40,"A":3.60},
        "Pinnacle": {"H":2.15,"D":3.45,"A":3.70},
        ...
      }
    """
    rows = []
    for book in BOOKS:
        if book in odds_by_book:
            row = {"Casa": book}
            for o in outcomes:
                row[o] = float(odds_by_book[book].get(o, np.nan))
            rows.append(row)
    # inclui qualquer casa fora do BOOKS
    for book, m in odds_by_book.items():
        if book not in BOOKS:
            row = {"Casa": book}
            for o in outcomes:
                row[o] = float(m.get(o, np.nan))
            rows.append(row)
    df = pd.DataFrame(rows)
    return df

def line_shopping(df: pd.DataFrame, outcomes: List[str]) -> Tuple[pd.DataFrame, Dict[str, Tuple[str,float]]]:
    """
    Retorna df com marcação 🏆 na melhor odd por outcome, e dict best.
    """
    df2 = df.copy()
    best = {}
    for o in outcomes:
        col = df2[o].astype(float)
        idx = col.idxmax()
        best_book = df2.loc[idx, "Casa"]
        best_odd = float(df2.loc[idx, o])
        best[o] = (best_book, best_odd)

        # marcação visual
        marks = []
        for i, val in col.items():
            if i == idx and not (np.isnan(val)):
                marks.append(f"{val:.3f} 🏆")
            else:
                marks.append("" if np.isnan(val) else f"{val:.3f}")
        df2[o] = marks

    return df2, best

def novig_probs_from_odds(odds: Dict[str, float]) -> Dict[str, float]:
    """
    No-vig por normalização: p~ = (1/odd)/sum(1/odd)
    Para mercados mutuamente exclusivos (1X2, ML/2way, etc.).
    """
    ps = {k: implied_prob(v) for k, v in odds.items()}
    s = sum(ps.values())
    return {k: float(p/s) for k, p in ps.items()}

def arb_exists(best: Dict[str, Tuple[str,float]]) -> Tuple[bool, float]:
    s = sum(1.0/odd for _, odd in best.values())
    return (s < 1.0), float(s)

def arb_ticket(best: Dict[str, Tuple[str,float]], total: float = 100.0) -> Tuple[pd.DataFrame, float]:
    s = sum(1.0/odd for _, odd in best.values())
    rows = []
    for outcome, (book, odd) in best.items():
        stake = total * (1.0/odd) / s
        rows.append([outcome, book, odd, stake, stake*odd])
    lucro = total*(1.0/s - 1.0)
    df = pd.DataFrame(rows, columns=["Seleção","Casa","Odd","Stake (R$)","Retorno Bruto"])
    return df, float(lucro)


# =========================================================
# PASSO 2 — Estatística/Modelagem
# (Poisson, Dixon–Coles, Skellam via grade)
# =========================================================

def dc_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float) -> float:
    # Dixon–Coles: ajustes para (0,0),(0,1),(1,0),(1,1)
    if x == 0 and y == 0:
        return 1 - (lam_h*lam_a*rho)
    if x == 0 and y == 1:
        return 1 + (lam_h*rho)
    if x == 1 and y == 0:
        return 1 + (lam_a*rho)
    if x == 1 and y == 1:
        return 1 - rho
    return 1.0

def score_matrix_poisson_dc(lam_h: float, lam_a: float, rho: float = 0.0, max_goals: int = 10) -> np.ndarray:
    mat = np.zeros((max_goals+1, max_goals+1), dtype=float)
    for x in range(max_goals+1):
        px = poisson.pmf(x, lam_h)
        for y in range(max_goals+1):
            py = poisson.pmf(y, lam_a)
            mat[x,y] = px*py*dc_tau(x,y,lam_h,lam_a,rho)
    mat = mat / mat.sum()
    return mat

def probs_1x2_from_scoremat(mat: np.ndarray) -> Dict[str, float]:
    # H: x>y, D: x==y, A: x<y
    d = float(np.trace(mat))
    h = float(np.tril(mat, -1).sum())
    a = float(np.triu(mat, 1).sum())
    return {"H": h, "D": d, "A": a}

def probs_btts_from_scoremat(mat: np.ndarray) -> Dict[str, float]:
    # BTTS Yes = P(x>=1 and y>=1)
    yes = float(mat[1:, 1:].sum())
    no = 1.0 - yes
    return {"BTTS_YES": yes, "BTTS_NO": no}

def probs_total_over_under(mat: np.ndarray, line: float = 2.5) -> Dict[str, float]:
    # linhas .5: Over se x+y > line
    max_g = mat.shape[0]-1
    over = 0.0
    for x in range(max_g+1):
        for y in range(max_g+1):
            if (x+y) > line:
                over += mat[x,y]
    return {"Over": float(over), "Under": float(1.0-over)}

def fit_rho_dc_mle(df_hist: pd.DataFrame, lam_h: float, lam_a: float) -> float:
    """
    Estima rho por MLE mantendo lambdas fixos.
    df_hist colunas: goals_home, goals_away
    """
    def nll(rho: float) -> float:
        rho = float(rho)
        if rho < -0.3 or rho > 0.3:
            return 1e9
        ll = 0.0
        for x, y in zip(df_hist["goals_home"], df_hist["goals_away"]):
            p = poisson.pmf(int(x), lam_h) * poisson.pmf(int(y), lam_a) * dc_tau(int(x), int(y), lam_h, lam_a, rho)
            ll += math.log(max(p, 1e-15))
        return -ll
    res = minimize(lambda z: nll(z[0]), x0=np.array([0.0]), method="Nelder-Mead")
    return float(np.clip(res.x[0], -0.3, 0.3))


# =========================================================
# PASSO 2 (extra) — Markov “forma” (W/D/L)
# =========================================================

def markov_transition_matrix(seq: List[str], states=("W","D","L"), laplace: float = 1.0) -> np.ndarray:
    idx = {s:i for i,s in enumerate(states)}
    k = len(states)
    C = np.zeros((k,k), dtype=float)
    for a,b in zip(seq[:-1], seq[1:]):
        if a in idx and b in idx:
            C[idx[a], idx[b]] += 1.0
    C += laplace
    return C / C.sum(axis=1, keepdims=True)

def markov_next_dist(current: str, P: np.ndarray, states=("W","D","L")) -> Dict[str, float]:
    idx = {s:i for i,s in enumerate(states)}
    i = idx[current]
    return {states[j]: float(P[i,j]) for j in range(len(states))}

def markov_to_1x2(home_next: Dict[str,float], away_next: Dict[str,float]) -> Dict[str,float]:
    h = home_next["W"] * away_next["L"]
    d = home_next["D"] * away_next["D"]
    a = away_next["W"] * home_next["L"]
    s = h+d+a
    if s <= 0:
        return {"H": 1/3, "D": 1/3, "A": 1/3}
    return {"H": float(h/s), "D": float(d/s), "A": float(a/s)}


# =========================================================
# PASSO 3 — ML (estrutura pronta) + calibração (Platt/Isotonic)
# =========================================================

def platt_calibrate_multiclass(p_raw: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """
    Calibração tipo Platt: LogisticRegression multinomial em log(p_raw).
    p_raw shape (n,3), y_true em {0,1,2}
    """
    eps = 1e-9
    X = np.log(np.clip(p_raw, eps, 1-eps))
    lr = LogisticRegression(max_iter=2000, multi_class="multinomial")
    lr.fit(X, y_true)
    return lr.predict_proba(X)

def isotonic_calibrate_ovr(p_raw: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """
    Isotonic 1-vs-rest e renormaliza.
    """
    n, k = p_raw.shape
    out = np.zeros_like(p_raw)
    for c in range(k):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_raw[:,c], (y_true==c).astype(int))
        out[:,c] = iso.predict(p_raw[:,c])
    out = out / out.sum(axis=1, keepdims=True)
    return out


# =========================================================
# PASSO 4 — Lógica Difusa (mínimo funcional) + centroide
# =========================================================

def tri(x: float, a: float, m: float, b: float) -> float:
    if x <= a or x >= b:
        return 0.0
    if x == m:
        return 1.0
    if x < m:
        return (x-a)/(m-a)
    return (b-x)/(b-m)

def fuzzy_1x2(attack: float, defense: float, fatigue: float) -> Dict[str,float]:
    """
    attack/defense/fatigue em [0,1]
    Regras mínimas (exemplo):
    - Win: ataque alto & defesa alta & fadiga baixa
    - Loss: ataque baixo OU fadiga alta
    - Draw: intermediário
    """
    atk_hi = tri(attack, 0.4, 0.8, 1.0)
    def_hi = tri(defense, 0.4, 0.8, 1.0)
    fat_lo = tri(1.0-fatigue, 0.4, 0.8, 1.0)

    win_mu  = min(atk_hi, def_hi, fat_lo)
    loss_mu = max(tri(1-attack, 0.4, 0.8, 1.0), tri(fatigue, 0.4, 0.8, 1.0))
    draw_mu = max(0.0, 1.0 - max(win_mu, loss_mu))

    s = win_mu + draw_mu + loss_mu
    if s <= 0:
        return {"H": 1/3, "D": 1/3, "A": 1/3}
    return {"H": float(win_mu/s), "D": float(draw_mu/s), "A": float(loss_mu/s)}


# =========================================================
# PASSO 5 — Prob final, fair, edge, EV, odd mínima
# =========================================================

def integrate_probs(p_classic: Dict[str,float], p_ml: Dict[str,float], p_fuzzy: Dict[str,float],
                    w=(0.4,0.4,0.2)) -> Dict[str,float]:
    keys = list(p_classic.keys())
    a,b,c = w
    out = {k: a*p_classic[k] + b*p_ml[k] + c*p_fuzzy[k] for k in keys}
    s = sum(out.values())
    return {k: float(v/s) for k,v in out.items()}

def fair_odd(p: float) -> float:
    p = max(min(p, 0.999999), 1e-12)
    return 1.0/p

def edge(p_est: float, odd: float) -> float:
    return p_est - (1.0/odd)

def ev_per_real(p_est: float, odd: float, stake: float = 1.0) -> float:
    return stake * (p_est*(odd-1.0) - (1.0-p_est))

def odd_min_operacional(p_est: float, min_edge: float = 0.03) -> float:
    denom = max(p_est - min_edge, 1e-12)
    return 1.0/denom


# =========================================================
# PASSO 6 — Portfólio, risco e Kelly
# =========================================================

def kelly_fraction(p: float, odd: float) -> float:
    b = odd - 1.0
    q = 1.0 - p
    f = (b*p - q) / max(b, 1e-12)
    return max(0.0, float(f))

def kelly_stake(bank: float, p: float, odd: float, frac: float = 0.25, unit: float = 20.0) -> float:
    f = kelly_fraction(p, odd)
    stake = bank * frac * f
    # piso 1u se tiver edge; caso contrário stake 0 é decidido fora
    return float(max(unit, stake))


# =========================================================
# PASSO 7 — Microestrutura: CLV, movimento e “timing”
# =========================================================

def clv(open_odd: float, close_odd: float) -> float:
    # positivo = você pegou prob implícita menor (odd maior) do que o fechamento
    return float((1.0/open_odd) - (1.0/close_odd))


# =========================================================
# PASSO 8 — Hedge (estrutura) e gatilhos (placeholder)
# =========================================================

@dataclass
class HedgePlan:
    trigger: str
    hedge_fraction_of_stake: float
    target_odd: float

def default_hedge_plan() -> HedgePlan:
    return HedgePlan(
        trigger="Se sair gol cedo contra sua posição OU xG parcial > 1.2 aos 30' (placeholder)",
        hedge_fraction_of_stake=0.20,
        target_odd=2.20
    )


# =========================================================
# PASSO 9 — Arbitragem (já implementado no Passo 1)
# =========================================================


# =========================================================
# PASSO 10 — Validação / Backtesting / Stress tests
# =========================================================

def backtest_basic(df_bets: pd.DataFrame) -> Dict[str,float]:
    """
    df_bets colunas mínimas:
      - y (1 se ganhou, 0 se perdeu)
      - odd
      - stake
      - open_odd (opcional)
      - close_odd (opcional)
    """
    y = df_bets["y"].astype(int).values
    odd = df_bets["odd"].astype(float).values
    stake = df_bets["stake"].astype(float).values

    pnl = np.where(y==1, stake*(odd-1.0), -stake)
    roi = pnl.sum() / max(stake.sum(), 1e-12)
    acc = float(y.mean())

    out = {"ROI": float(roi), "Acerto": float(acc)}

    if "open_odd" in df_bets.columns and "close_odd" in df_bets.columns:
        clvs = (1.0/df_bets["open_odd"].astype(float)) - (1.0/df_bets["close_odd"].astype(float))
        out["CLV_medio"] = float(clvs.mean())

    return out

def stress_test_probs(p_base: Dict[str,float], deltas: Dict[str,float]) -> Dict[str,Dict[str,float]]:
    """
    Ex.: deltas = {"H":+0.02,"A":-0.02} e renormaliza.
    """
    p = p_base.copy()
    for k,v in deltas.items():
        p[k] = max(0.0, p.get(k,0.0) + v)
    s = sum(p.values())
    return {"stressed": {k: float(v/s) for k,v in p.items()}}


# =========================================================
# RELATÓRIO no formato do seu template
# =========================================================

@dataclass
class BetPick:
    selection: str
    book: str
    odd: float
    stake: float
    retorno_pot: float
    odd_min: float
    p_est: float
    edge: float
    ev_1r: float

def format_table_main(pick: BetPick) -> pd.DataFrame:
    return pd.DataFrame([{
        "Seleção": pick.selection,
        "Casa": pick.book,
        "Odd": round(pick.odd, 3),
        "Stake (R$)": round(pick.stake, 2),
        "Retorno Pot.": round(pick.retorno_pot, 2),
        "Odd Mínima": round(pick.odd_min, 3),
    }])

def choose_pick(best: Dict[str,Tuple[str,float]], p_final: Dict[str,float],
                outcome: str, bank: float, min_edge: float = 0.03,
                kelly_frac: float = 0.25, unit: float = 20.0) -> Tuple[str, Optional[BetPick]]:
    book, odd = best[outcome]
    p = float(p_final[outcome])

    ed = edge(p, odd)
    oddmin = odd_min_operacional(p, min_edge=min_edge)
    ev1 = ev_per_real(p, odd, stake=1.0)

    if ed < min_edge:
        return "NÃO VALE A PENA", None

    stake = kelly_stake(bank, p, odd, frac=kelly_frac, unit=unit)
    return "VALE A PENA", BetPick(
        selection=outcome,
        book=book,
        odd=odd,
        stake=stake,
        retorno_pot=stake*odd,
        odd_min=oddmin,
        p_est=p,
        edge=ed,
        ev_1r=ev1
    )


# =========================================================
# Monte Carlo (>=100k) — IC95%
# =========================================================

def mc_from_scoremat(mat: np.ndarray, N: int = 100_000, seed: int = 7) -> Dict[str,float]:
    rng = np.random.default_rng(seed)
    max_g = mat.shape[0]-1
    flat = mat.reshape(-1)
    idx = rng.choice(len(flat), size=N, p=flat)

    xs = idx // (max_g+1)
    ys = idx %  (max_g+1)

    h = float((xs > ys).mean())
    d = float((xs == ys).mean())
    a = float((xs < ys).mean())

    def ci(p):
        se = math.sqrt(p*(1-p)/N)
        return (max(0.0, p-1.96*se), min(1.0, p+1.96*se), se)

    hlo,hhi,hse = ci(h)
    dlo,dhi,dse = ci(d)
    alo,ahi,ase = ci(a)

    return {
        "N": float(N),
        "H": h, "H_se": hse, "H_ci95_lo": hlo, "H_ci95_hi": hhi,
        "D": d, "D_se": dse, "D_ci95_lo": dlo, "D_ci95_hi": dhi,
        "A": a, "A_se": ase, "A_ci95_lo": alo, "A_ci95_hi": ahi,
    }


# =========================================================
# Função principal de análise do evento
# =========================================================

def analyze_event(
    odds_by_book: Dict[str, Dict[str,float]],
    outcomes: List[str],
    # Modelo clássico (você pode trocar por regressões de xG/Elo etc.)
    lam_h: float,
    lam_a: float,
    rho: float,
    # Markov forma (seq W/D/L)
    home_seq: List[str],
    away_seq: List[str],
    # Difusa (features normalizadas 0-1)
    attack: float,
    defense: float,
    fatigue: float,
    # Param risco
    bank: float = 1000.0,
    unit: float = 20.0,
    min_edge: float = 0.03,
    kelly_frac: float = 0.25,
    pick_outcome: str = "H",
    mc_N: int = 200_000
) -> Dict[str, object]:
    # Passo 1: tabela multi-casas
    df_line = to_line_df(odds_by_book, outcomes)
    df_ls, best = line_shopping(df_line, outcomes)

    # no-vig pela melhor linha (referência)
    best_odds_simple = {k: v[1] for k,v in best.items()}
    p_novig = novig_probs_from_odds(best_odds_simple)

    # arbitragem
    is_arb, s_inv = arb_exists(best)
    arb_df, arb_profit = (None, None)
    if is_arb:
        arb_df, arb_profit = arb_ticket(best, total=100.0)

    # Passo 2: clássico Poisson/DC
    mat = score_matrix_poisson_dc(lam_h, lam_a, rho=rho, max_goals=10)
    p_classic = probs_1x2_from_scoremat(mat)

    # Passo 2: Markov forma
    P_h = markov_transition_matrix(home_seq)
    P_a = markov_transition_matrix(away_seq)
    home_next = markov_next_dist(home_seq[-1], P_h)
    away_next = markov_next_dist(away_seq[-1], P_a)
    p_markov = markov_to_1x2(home_next, away_next)

    # Passo 3: ML (placeholder = Markov; aqui você pluga seu modelo real)
    p_ml = p_markov

    # Passo 4: Difusa
    p_fuzzy = fuzzy_1x2(attack, defense, fatigue)

    # Passo 5: integração
    p_final = integrate_probs(p_classic, p_ml, p_fuzzy, w=(0.4,0.4,0.2))

    # Passo 5–6: decisão
    verdict, pick = choose_pick(best, p_final, pick_outcome, bank=bank,
                                min_edge=min_edge, kelly_frac=kelly_frac, unit=unit)

    # Monte Carlo + IC95%
    mc = mc_from_scoremat(mat, N=mc_N)

    # Monta output
    out = {
        "line_shopping_table": df_ls,
        "best_odds": best,
        "no_vig_reference": p_novig,
        "arbitrage_exists": is_arb,
        "arbitrage_sum_inv": s_inv,
        "arbitrage_ticket_R$100": arb_df,
        "arbitrage_profit_R$100": arb_profit,
        "p_classic": p_classic,
        "p_ml": p_ml,
        "p_fuzzy": p_fuzzy,
        "p_final": p_final,
        "mc_1x2": mc,
        "verdict": verdict,
        "pick": pick,
        "hedge_plan": default_hedge_plan(),
    }
    return out


# =========================================================
# DEMO (troque pelos seus dados reais)
# =========================================================

def main_demo():
    odds_by_book = {
        "Bet365": {"H": 2.10, "D": 3.35, "A": 3.60},
        "Betano": {"H": 2.15, "D": 3.30, "A": 3.55},
        "Pinnacle": {"H": 2.18, "D": 3.38, "A": 3.66},
        "Superbet": {"H": 2.12, "D": 3.28, "A": 3.58},
    }

    res = analyze_event(
        odds_by_book=odds_by_book,
        outcomes=["H","D","A"],
        lam_h=1.55,
        lam_a=1.10,
        rho=-0.06,
        home_seq=list("WWDWLWDLWW"),
        away_seq=list("LDDLWLLDWL"),
        attack=0.62,
        defense=0.58,
        fatigue=0.35,
        bank=1000.0,
        unit=20.0,
        min_edge=0.03,
        kelly_frac=0.25,
        pick_outcome="H",
        mc_N=200_000
    )

    # ====== SAÍDA no seu formato ======
    print("VEREDITO:", res["verdict"])
    print("\nTABELA LINE SHOPPING (🏆 melhor odd):")
    print(res["line_shopping_table"].to_string(index=False))

    print("\nNo-vig (referência pela melhor linha):", res["no_vig_reference"])

    if res["arbitrage_exists"]:
        print("\nARBITRAGEM: EXISTE (Σ1/odd < 1)")
        print(res["arbitrage_ticket_R$100"].to_string(index=False))
        print("Lucro garantido em R$100:", round(res["arbitrage_profit_R$100"], 2))
    else:
        print("\nARBITRAGEM: NÃO")

    print("\nProbabilidades:")
    print("Clássico (Poisson/DC):", res["p_classic"])
    print("ML (placeholder):", res["p_ml"])
    print("Difuso:", res["p_fuzzy"])
    print("Final (0.4/0.4/0.2):", res["p_final"])

    print("\nMonte Carlo (IC95%):")
    mc = res["mc_1x2"]
    print({k: (round(v,6) if isinstance(v,float) else v) for k,v in mc.items()})

    if res["pick"] is None:
        print("\nTABELA DA APOSTA: (sem aposta; edge < 3%)")
    else:
        pick = res["pick"]
        df_pick = format_table_main(pick)
        print("\nTABELA DA APOSTA (Principal):")
        print(df_pick.to_string(index=False))

        print("\nProbabilidades & EV:")
        print("p_est:", round(pick.p_est, 4))
        print("odd justa:", round(fair_odd(pick.p_est), 3))
        print("edge:", round(pick.edge, 4))
        print("EV por R$1:", round(pick.ev_1r, 4))

        print("\nPlano de hedge (placeholder):", res["hedge_plan"])

if __name__ == "__main__":
    main_demo()