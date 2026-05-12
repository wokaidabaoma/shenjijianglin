#!/usr/bin/env python3
"""
s7.1 — MO期权四大基础策略 + 合成升贴水择时（国联期货研报复现）
================================================================
数据源（均在脚本上级目录 MO-DATA/ 下）：
  option_greeks_b76_daily.csv  : MO期权日线数据（含Greeks、结算价）
  future_data.xlsx             : IM期货日线数据（含滚动贴水收益率）

执行价格：s_dq_settle ± 0.55 滑点（日频，无需bid/ask）
基准：
  bench_spot : 买入持有中证1000现货（index_close）
  bench_im   : 滚动持有IM多头 = bench_spot + initial × cum_spread_profit_pct
               【加法公式，修正了乘法误差（原始乘法会高估约4个百分点）】

【三处核心修正（相比上一版本）】
  ① bench_im 公式：乘法 → 加法
    IM总收益 = 现货收益 + 基差收敛收益（两者加总，不能相乘）
  ② 基准对标逻辑：
    always_on=True  (研报3.2)：主基准 = 现货（研报Table2/3用的就是现货）
    always_on=False (研报3.1)：主基准 = IM多头（研报3.1对标IC期货）
  ③ start_date 参数：
    填 '2025-01-01' 对齐研报回测区间（信号仍用全量历史计算，只截取策略执行区间）
    填 None 使用全量数据（2022-2026）

【两种运行模式】
  always_on = True  → 研报3.2：持续持仓+自动换月（主模式）
  always_on = False → 研报3.1+3.2：仅在升贴水信号时持仓

【四大子策略】
  BullSpread   : 买ITM 2% Call + 卖OTM 5% Call（当月 exp_slot=1）
  ShortPut     : 卖ITM 5% Put（当月）
  CoveredCall  : 买现货(index_close等值) + 卖OTM 5% Call（当月）
  ShortStraddle: 卖OTM 2% Call + 卖OTM 2% Put（当月）

【升贴水信号（研报3.1）】
  ΔS = (C_settle - P_settle + K·e^{-rT}) - index_close
  信号始终在全量历史上计算（保证252日窗口充足）
  开仓：ΔS < 10%分位 且 ΔS > 前日ΔS → 次日执行
  平仓：ΔS > 50%分位 且 ΔS < 前日ΔS → 次日执行
================================================================
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['STHeiti', 'PingFang HK', 'Heiti TC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ──────────────────────────────────────────────────────────────
#  路径配置
#  脚本位于 MO-DATA/s7-guolian/ ，数据位于 MO-DATA/
# ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent          # MO-DATA/s7-guolian/
DATA_DIR = BASE_DIR.parent                # MO-DATA/
OUT_DIR  = BASE_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 期权日线CSV（兼容带时间戳前缀的文件名）
_opt_cands = (
    list(DATA_DIR.glob('option_greeks_b76_daily*.csv'))
    + list(DATA_DIR.glob('*option_greeks_b76_daily*.csv'))
)
if not _opt_cands:
    raise FileNotFoundError(f'找不到 option_greeks_b76_daily*.csv，请检查 {DATA_DIR}')
OPT_CSV  = sorted(_opt_cands)[-1]

FUT_XLSX = DATA_DIR / 'future_data.xlsx'


# ══════════════════════════════════════════════════════════════
class BacktestEngine:
    """
    参数：
      rolling_window    : 信号滚动窗口（交易日数，默认252）
      low_percentile    : 开仓分位数（默认10%）
      mid_percentile    : 平仓分位数（默认50%）
      bull_itm_pct      : BullSpread买腿ITM（2%）
      bull_otm_pct      : BullSpread卖腿OTM（5%）
      short_put_itm_pct : ShortPut卖腿ITM（5%）
      cc_otm_pct        : CoveredCall卖腿OTM（5%）
      straddle_otm_pct  : ShortStraddle双卖OTM（2%）
      slippage          : 单腿滑点点数（0.55）
      always_on         : True=持续持仓，False=信号择时
    """

    STRATEGIES = ['BullSpread', 'ShortPut', 'CoveredCall', 'ShortStraddle']

    def __init__(
        self,
        rolling_window:    int   = 252,
        low_percentile:    float = 0.10,
        mid_percentile:    float = 0.50,
        bull_itm_pct:      float = 0.02,
        bull_otm_pct:      float = 0.05,
        short_put_itm_pct: float = 0.05,
        cc_otm_pct:        float = 0.05,
        straddle_otm_pct:  float = 0.02,
        slippage:          float = 0.55,
        always_on:         bool  = True,
        start_date:        str   = None,   # 回测起始日，None=使用全部数据
                                           # 研报3.2复现填 '2025-01-01'
    ):
        self.roll_win   = rolling_window
        self.low_pct    = low_percentile
        self.mid_pct    = mid_percentile
        self.bull_itm   = bull_itm_pct
        self.bull_otm   = bull_otm_pct
        self.sp_itm     = short_put_itm_pct
        self.cc_otm     = cc_otm_pct
        self.st_otm     = straddle_otm_pct
        self.slip       = slippage
        self.always_on  = always_on
        self.start_date = pd.Timestamp(start_date) if start_date else None
        self.MULT       = 100

    # ──────────────────────────────────────────────────────────
    #  数据加载
    # ──────────────────────────────────────────────────────────

    def load_data(self) -> Tuple[Dict[pd.Timestamp, pd.DataFrame], pd.DataFrame]:
        """
        加载期权和期货数据。
        返回：
          snaps : {trade_date → 当日所有期权行的DataFrame}
          fut   : 期货日线DataFrame（含 index_close、cum_spread_profit_pct）
        """
        print(f'[1/4] 加载期权数据: {OPT_CSV.name}')
        opt = pd.read_csv(OPT_CSV, parse_dates=['trade_date', 'delivery_date'])
        opt = opt[opt['exp_slot'].isin([1, 2])].copy()
        print(f'  行数={len(opt):,}  '
              f'日期={opt["trade_date"].min().date()}~{opt["trade_date"].max().date()}')

        snaps: Dict[pd.Timestamp, pd.DataFrame] = {
            td: grp.reset_index(drop=True)
            for td, grp in opt.groupby('trade_date', sort=True)
        }

        print(f'[2/4] 加载期货数据: {FUT_XLSX.name}')
        fut = pd.read_excel(FUT_XLSX, sheet_name='enhance_4', header=0)
        # trade_date 存为 Excel 序列号，需转换
        fut['trade_date'] = pd.to_datetime(
            fut['trade_date'].astype(int), unit='D', origin='1899-12-30'
        )
        fut = fut.sort_values('trade_date').reset_index(drop=True)
        print(f'  行数={len(fut)}  '
              f'日期={fut["trade_date"].min().date()}~{fut["trade_date"].max().date()}')
        return snaps, fut

    # ──────────────────────────────────────────────────────────
    #  信号计算（研报3.1）
    # ──────────────────────────────────────────────────────────

    def compute_signal(
        self,
        snaps: Dict[pd.Timestamp, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        每日用当月(exp_slot=1)ATM期权结算价计算合成升贴水ΔS。
        公式：ΔS = (C_settle - P_settle + K·e^{-rT}) - index_close
        信号（t日生成，t+1日执行）：
          raw_open  = ΔS_t < rolling_10pct AND ΔS_t > ΔS_{t-1}
          raw_close = ΔS_t > rolling_50pct AND ΔS_t < ΔS_{t-1}
          exec_open  = raw_open.shift(1)
          exec_close = raw_close.shift(1)
        """
        print('[3/4] 计算合成升贴水信号...')
        rows = []
        for td, snap in sorted(snaps.items()):
            m1 = snap[snap['exp_slot'] == 1].copy()
            spot = float(m1['index_close'].iloc[0]) if not m1.empty else np.nan
            delta_s = np.nan
            atm_K   = np.nan

            if not m1.empty:
                m1['atm_dist'] = (m1['moneyness'] - 1.0).abs()
                c_row = m1[m1['call_put'] == 'C'].nsmallest(1, 'atm_dist')
                p_row = m1[m1['call_put'] == 'P'].nsmallest(1, 'atm_dist')
                if not c_row.empty and not p_row.empty:
                    c = c_row.iloc[0]; p = p_row.iloc[0]
                    K = float(c['strike_price'])
                    T = max(float(c['T_year']), 1.0 / 365)
                    r = float(c['r'])
                    s_syn   = float(c['s_dq_settle']) - float(p['s_dq_settle']) + K * np.exp(-r * T)
                    delta_s = s_syn - spot
                    atm_K   = K

            rows.append({'trade_date': td, 'delta_s': delta_s,
                         'spot': spot, 'atm_K': atm_K})

        sig = pd.DataFrame(rows).sort_values('trade_date').reset_index(drop=True)
        sig['delta_s'] = sig['delta_s'].ffill()

        # 滚动分位数：窗口满才产生信号
        sig['ds_lo']   = sig['delta_s'].rolling(self.roll_win, min_periods=self.roll_win).quantile(self.low_pct)
        sig['ds_mid']  = sig['delta_s'].rolling(self.roll_win, min_periods=self.roll_win).quantile(self.mid_pct)
        sig['ds_prev'] = sig['delta_s'].shift(1)

        raw_open  = (sig['delta_s'] < sig['ds_lo'])  & (sig['delta_s'] > sig['ds_prev'])
        raw_close = (sig['delta_s'] > sig['ds_mid']) & (sig['delta_s'] < sig['ds_prev'])
        sig['exec_open']  = raw_open.shift(1).fillna(False)
        sig['exec_close'] = raw_close.shift(1).fillna(False)

        print(f'  有效信号天数={sig["ds_lo"].notna().sum()}（前{self.roll_win}日静默）')
        print(f'  开仓信号={int(sig["exec_open"].sum())}次  平仓信号={int(sig["exec_close"].sum())}次')
        return sig

    # ──────────────────────────────────────────────────────────
    #  合约查找与执行价格
    # ──────────────────────────────────────────────────────────

    def _find_contract(
        self,
        snap: pd.DataFrame,
        cp: str,
        spot: float,
        moneyness: float,
        exp_slot: int = 1,
    ) -> Optional[pd.Series]:
        """
        找目标行权价合约（优先选有成交量的，流动性不足时放宽到结算价>0）。
        moneyness>0 → K>spot（OTM call / ITM put）
        moneyness<0 → K<spot（ITM call / OTM put）
        """
        base = snap[(snap['exp_slot'] == exp_slot) & (snap['call_put'] == cp)
                    & (snap['s_dq_settle'] > 0)].copy()
        cands = base[base['s_dq_volume'] > 0]
        if cands.empty:
            cands = base   # 放宽：无成交但有结算价
        if cands.empty:
            return None
        cands = cands.copy()
        cands['_d'] = (cands['strike_price'] - spot * (1.0 + moneyness)).abs()
        return cands.sort_values('_d').iloc[0]

    def _buy_px(self, row: pd.Series) -> float:
        return float(row['s_dq_settle']) + self.slip

    def _sell_px(self, row: pd.Series) -> float:
        return max(float(row['s_dq_settle']) - self.slip, 0.0)

    # ──────────────────────────────────────────────────────────
    #  建仓
    # ──────────────────────────────────────────────────────────

    def _build_legs(
        self,
        strategy: str,
        snap: pd.DataFrame,
        spot: float,
    ) -> Tuple[List[dict], float, float]:
        """
        返回 (legs, cash_delta, spot_held)
          cash_delta > 0 = 净支出；< 0 = 净收入（权利金）
        """
        legs: List[dict] = []
        cash_delta = 0.0

        if strategy == 'BullSpread':
            buy_c = self._find_contract(snap, 'C', spot, -self.bull_itm)
            sel_c = self._find_contract(snap, 'C', spot, +self.bull_otm)
            if buy_c is None or sel_c is None:
                return [], 0.0, 0.0
            pb = self._buy_px(buy_c); ps = self._sell_px(sel_c)
            cash_delta = pb - ps
            legs = [_make_leg('buy','C',buy_c,pb), _make_leg('sell','C',sel_c,ps)]

        elif strategy == 'ShortPut':
            sel_p = self._find_contract(snap, 'P', spot, +self.sp_itm)
            if sel_p is None:
                return [], 0.0, 0.0
            ps = self._sell_px(sel_p)
            cash_delta = -ps
            legs = [_make_leg('sell','P',sel_p,ps)]

        elif strategy == 'CoveredCall':
            sel_c = self._find_contract(snap, 'C', spot, +self.cc_otm)
            if sel_c is None:
                return [], 0.0, 0.0
            ps       = self._sell_px(sel_c)
            spot_buy = spot + self.slip
            cash_delta = spot_buy - ps
            legs = [
                {'side':'spot','call_put':None,'strike':None,
                 'delivery_date':None,'open_px':spot_buy},
                _make_leg('sell','C',sel_c,ps),
            ]
            return legs, cash_delta, spot_buy

        elif strategy == 'ShortStraddle':
            sel_c = self._find_contract(snap, 'C', spot, +self.st_otm)
            sel_p = self._find_contract(snap, 'P', spot, -self.st_otm)
            if sel_c is None or sel_p is None:
                return [], 0.0, 0.0
            pc = self._sell_px(sel_c); pp = self._sell_px(sel_p)
            cash_delta = -(pc + pp)
            legs = [_make_leg('sell','C',sel_c,pc), _make_leg('sell','P',sel_p,pp)]

        return legs, cash_delta, 0.0

    # ──────────────────────────────────────────────────────────
    #  平仓 & MTM
    # ──────────────────────────────────────────────────────────

    def _close_legs(
        self,
        legs: List[dict],
        snap: pd.DataFrame,
        spot: float,
        force_expiry: bool = False,
    ) -> float:
        """平仓现金流入总额。force_expiry=True：按内在价值结算。"""
        total = 0.0
        for leg in legs:
            if leg['side'] == 'spot':
                total += spot - self.slip
                continue
            rows = snap[
                (snap['call_put'] == leg['call_put'])
                & (snap['strike_price'] == leg['strike'])
                & (snap['delivery_date'] == leg['delivery_date'])
            ]
            if rows.empty or force_expiry:
                K  = leg['strike']
                iv = max(spot-K,0) if leg['call_put']=='C' else max(K-spot,0)
                total += iv if leg['side']=='buy' else -iv
                continue
            r = rows.iloc[0]
            total += max(self._sell_px(r),0) if leg['side']=='buy' else -self._buy_px(r)
        return total

    def _mtm_value(
        self,
        legs: List[dict],
        snap: pd.DataFrame,
        spot: float,
    ) -> float:
        """日终MTM：结算价为基准。"""
        total = 0.0
        for leg in legs:
            if leg['side'] == 'spot':
                total += spot; continue
            rows = snap[
                (snap['call_put'] == leg['call_put'])
                & (snap['strike_price'] == leg['strike'])
                & (snap['delivery_date'] == leg['delivery_date'])
            ]
            if rows.empty:
                K  = leg['strike']
                iv = max(spot-K,0) if leg['call_put']=='C' else max(K-spot,0)
                total += iv if leg['side']=='buy' else -iv
                continue
            settle = float(rows.iloc[0]['s_dq_settle'])
            total += settle if leg['side']=='buy' else -settle
        return total

    # ──────────────────────────────────────────────────────────
    #  单策略回测
    # ──────────────────────────────────────────────────────────

    def _run_strategy(
        self,
        strategy: str,
        signal_df: pd.DataFrame,
        snaps: Dict[pd.Timestamp, pd.DataFrame],
        initial_capital: float,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        open_dates  = set(signal_df.loc[signal_df['exec_open'],  'trade_date'])
        close_dates = set(signal_df.loc[signal_df['exec_close'], 'trade_date'])
        trade_dates = sorted(snaps.keys())

        cash     = initial_capital
        position = 'flat'
        legs: List[dict] = []
        trades: List[dict] = []
        nav_rows: List[dict] = []

        for td in trade_dates:
            snap = snaps[td]
            spot = float(snap['index_close'].iloc[0])

            # 1. 到期换月
            if position == 'long' and legs:
                expired = any(
                    l['side'] != 'spot'
                    and l['delivery_date'] is not None
                    and pd.Timestamp(l['delivery_date']).date() == td.date()
                    for l in legs
                )
                if expired:
                    cash += self._close_legs(legs, snap, spot, force_expiry=True)
                    trades.append({'date':td,'action':'expiry_settle',
                                   'cash':round(cash,2),'note':f'spot={spot:.1f}'})
                    legs = []
                    new_legs, cd, _ = self._build_legs(strategy, snap, spot)
                    if new_legs and cash >= max(cd, 0):
                        cash -= cd; legs = new_legs
                        trades.append({'date':td,'action':'rollover_open',
                                       'cost':round(cd,2),'cash':round(cash,2),
                                       'note':f'spot={spot:.1f}'})
                    else:
                        position = 'flat'

            # 2. 平仓信号
            if (not self.always_on) and position == 'long' and td in close_dates and legs:
                pnl = self._close_legs(legs, snap, spot)
                cash += pnl
                trades.append({'date':td,'action':'signal_close',
                                'pnl':round(pnl,2),'cash':round(cash,2)})
                legs = []; position = 'flat'

            # 3. 开仓
            should_open = (
                (self.always_on and td == trade_dates[0])
                or (not self.always_on and td in open_dates)
            )
            if position == 'flat' and should_open:
                new_legs, cd, _ = self._build_legs(strategy, snap, spot)
                if new_legs and cash >= max(cd, 0):
                    cash -= cd; legs = new_legs; position = 'long'
                    trades.append({'date':td,'action':'open',
                                   'cost':round(cd,2),'cash':round(cash,2),
                                   'note':f'spot={spot:.1f}'})

            # 4. 日终NAV
            nav = cash + (self._mtm_value(legs, snap, spot) if position=='long' and legs else 0.0)
            nav_rows.append({'trade_date': td, 'nav': nav})

        nav_df    = pd.DataFrame(nav_rows)
        trades_df = pd.DataFrame(trades)
        n_open = (trades_df['action'].isin(['open','rollover_open'])).sum() if not trades_df.empty else 0
        final  = nav_df['nav'].iloc[-1] if not nav_df.empty else initial_capital
        print(f'    建仓{n_open}次  末期NAV={final:,.1f}  总收益={(final/initial_capital-1)*100:+.2f}%')
        return nav_df, trades_df

    # ──────────────────────────────────────────────────────────
    #  基准（现货 + IM多头）
    # ──────────────────────────────────────────────────────────

    def _make_benchmark(
        self,
        snaps: Dict[pd.Timestamp, pd.DataFrame],
        fut: pd.DataFrame,
        initial_capital: float,
    ) -> pd.DataFrame:
        """
        bench_spot = index_close归一化
        bench_im   = bench_spot × (1 + cum_spread_profit_pct)
          cum_spread_profit_pct 已包含IM期货相对现货的累计贴水收益
        """
        rows = [(td, float(snaps[td]['index_close'].iloc[0])) for td in sorted(snaps)]
        bench = pd.DataFrame(rows, columns=['trade_date','spot']).set_index('trade_date')
        bench['bench_spot'] = bench['spot'] / bench['spot'].iloc[0] * initial_capital

        fut_idx = fut.set_index('trade_date')[['cum_spread_profit_pct']]
        bench   = bench.join(fut_idx, how='left')
        bench['cum_spread_profit_pct'] = bench['cum_spread_profit_pct'].ffill().fillna(0.0)

        # 修正：加法公式（加法 ≠ 乘法）
        # IM总收益 = 现货收益 + 基差收敛收益（两者相加，不相乘）
        # bench_im = initial × (1 + spot_ret + cum_basis)
        #          = bench_spot + initial × cum_basis
        bench['bench_im'] = bench['bench_spot'] + initial_capital * bench['cum_spread_profit_pct']
        return bench[['bench_spot','bench_im','spot']]

    # ──────────────────────────────────────────────────────────
    #  绩效指标
    # ──────────────────────────────────────────────────────────

    def _metrics(self, nav_df, bench, initial_capital) -> dict:
        if nav_df.empty:
            return {}
        nav       = nav_df.set_index('trade_date')['nav']
        n_days    = max((nav.index[-1] - nav.index[0]).days, 1)
        total_ret = nav.iloc[-1] / initial_capital - 1
        ann_ret   = (1 + total_ret) ** (365 / n_days) - 1
        max_dd    = ((nav - nav.cummax()) / nav.cummax()).min()
        dr        = nav.pct_change().dropna()
        sharpe    = dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 0 else 0.0
        b_sp      = bench['bench_spot'].reindex(nav.index, method='ffill')
        b_im      = bench['bench_im'].reindex(nav.index, method='ffill')
        return {
            'total_ret':   total_ret,
            'ann_ret':     ann_ret,
            'max_dd':      max_dd,
            'sharpe':      sharpe,
            'excess_spot': total_ret - (b_sp.iloc[-1]/initial_capital - 1),
            'excess_im':   total_ret - (b_im.iloc[-1]/initial_capital - 1),
        }

    # ──────────────────────────────────────────────────────────
    #  打印汇总
    # ──────────────────────────────────────────────────────────

    def _print_summary(self, metrics, bench, initial_capital):
        n_days = (bench.index[-1] - bench.index[0]).days
        sp_ann = (bench['bench_spot'].iloc[-1]/initial_capital)**(365/max(n_days,1)) - 1
        im_ann = (bench['bench_im'].iloc[-1]  /initial_capital)**(365/max(n_days,1)) - 1
        mode   = '持续持仓(3.2)' if self.always_on else '择时入场(3.1+3.2)'
        # 研报3.2用现货作基准；3.1择时用IM基准
        primary_excess = 'excess_spot' if self.always_on else 'excess_im'
        primary_label  = '超额vs现货' if self.always_on else '超额vsIM'
        print(f'\n{"="*76}')
        print(f'  s7.1  MO期权  {mode}  窗口={self.roll_win}日')
        print(f'  现货年化={sp_ann:+.2%}  IM多头年化={im_ann:+.2%}')
        print(f'  研报对标基准：{"现货（研报3.2）" if self.always_on else "IM多头（研报3.1）"}')
        print(f'  {"策略":<16}{"年化":>8}{"MaxDD":>8}{"Sharpe":>8}{primary_label:>12}{"另一超额":>10}')
        print('-'*76)
        for s in self.STRATEGIES:
            m = metrics.get(s,{})
            if not m: print(f'  {s:<16}  无数据'); continue
            primary = m.get(primary_excess, 0)
            other   = m.get('excess_im' if self.always_on else 'excess_spot', 0)
            print(f'  {s:<16}{m["ann_ret"]:>+8.2%}{m["max_dd"]:>8.2%}'
                  f'{m["sharpe"]:>8.2f}{primary:>+12.2%}{other:>+10.2%}')
        print('='*76)

    # ──────────────────────────────────────────────────────────
    #  图表
    # ──────────────────────────────────────────────────────────

    def _plot(self, nav_dict, signal_df, bench, metrics, initial_capital, file_pfx):
        C = {'BullSpread':'#2196f3','ShortPut':'#e74c3c',
             'CoveredCall':'#27ae60','ShortStraddle':'#f39c12'}
        mode = '持续持仓' if self.always_on else '择时入场'
        date_range = f'{bench.index[0].strftime("%Y-%m")} ~ {bench.index[-1].strftime("%Y-%m")}'
        fig = plt.figure(figsize=(20,16))
        gs  = gridspec.GridSpec(3,2, figure=fig, hspace=0.46, wspace=0.30)
        fig.suptitle(
            f's7.1 — MO期权四大基础策略（{mode}）  {date_range}\n'
            f'窗口={self.roll_win}日  开仓<{self.low_pct:.0%}  平仓>{self.mid_pct:.0%}  '
            f'滑点={self.slip}pt',
            fontsize=11, y=1.01
        )

        ax1 = fig.add_subplot(gs[0,:])
        ax1.set_facecolor('#fdfdfd')
        ax1.plot(bench.index, bench['bench_spot'], color='#95a5a6', lw=1.2,
                 ls='--', alpha=0.9, label='现货（买入持有）')
        ax1.plot(bench.index, bench['bench_im'],   color='#7f8c8d', lw=1.0,
                 ls=':', alpha=0.9, label='IM多头（含实际贴水，加法公式）')
        # 图例超额收益标注：3.2用vs现货，3.1用vsIM
        exc_key   = 'excess_spot' if self.always_on else 'excess_im'
        exc_label = '超额vs现货' if self.always_on else '超额vsIM'
        for s, nd in nav_dict.items():
            if nd.empty: continue
            nav = nd.set_index('trade_date')['nav']; m = metrics.get(s,{})
            ax1.plot(nav.index, nav.values, color=C[s], lw=1.5,
                     label=(f'{s}  年化={m.get("ann_ret",0):+.1%}'
                            f'  MaxDD={m.get("max_dd",0):.1%}'
                            f'  {exc_label}={m.get(exc_key,0):+.1%}'))
        ax1.axhline(initial_capital, color='#bdc3c7', lw=0.6, ls=':')
        ax1.set_title('四大策略净值曲线 vs 基准', fontsize=11)
        ax1.set_ylabel('净值（点）')
        ax1.legend(fontsize=7.5, ncol=2, loc='upper left', framealpha=0.85)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax1.tick_params(axis='x', rotation=30); ax1.grid(True, alpha=0.2)

        ax2 = fig.add_subplot(gs[1,:])
        ax2.set_facecolor('#fdfdfd')
        s2 = signal_df.set_index('trade_date')
        ax2.plot(s2.index, s2['delta_s'], color='#2c3e50', lw=0.9, label='ΔS')
        ax2.plot(s2.index, s2['ds_lo'],  color='#e74c3c', lw=0.8, ls='--',
                 label=f'低位分位({self.low_pct:.0%})')
        ax2.plot(s2.index, s2['ds_mid'], color='#27ae60', lw=0.8, ls='--',
                 label=f'中位分位({self.mid_pct:.0%})')
        op = s2[s2['exec_open']]; cl = s2[s2['exec_close']]
        ax2.scatter(op.index, op['delta_s'], marker='^', color='#27ae60', s=35, zorder=5, label='开仓')
        ax2.scatter(cl.index, cl['delta_s'], marker='v', color='#e74c3c', s=35, zorder=5, label='平仓')
        ax2.axhline(0, color='#bdc3c7', lw=0.5, ls=':')
        ax2.set_title('合成升贴水 ΔS = (C_settle − P_settle + K·e^{−rT}) − index_close', fontsize=10)
        ax2.set_ylabel('ΔS（点）')
        ax2.legend(fontsize=8, ncol=3, loc='upper right', framealpha=0.85)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax2.tick_params(axis='x', rotation=30); ax2.grid(True, alpha=0.2)

        ax3 = fig.add_subplot(gs[2,0]); ax3.set_facecolor('#fdfdfd')
        names = self.STRATEGIES
        dd_v  = [metrics.get(s,{}).get('max_dd',0)*100 for s in names]
        bars  = ax3.barh(range(len(names)), dd_v, color=[C[s] for s in names],
                         alpha=0.85, edgecolor='white')
        for bar, v in zip(bars, dd_v):
            ax3.text(v-0.05, bar.get_y()+bar.get_height()/2,
                     f'{v:.1f}%', va='center', ha='right', fontsize=9)
        ax3.set_yticks(range(len(names))); ax3.set_yticklabels(names, fontsize=9)
        ax3.set_title('最大回撤（%）', fontsize=10); ax3.set_xlabel('%')
        ax3.grid(axis='x', alpha=0.2)

        ax4 = fig.add_subplot(gs[2,1]); ax4.set_facecolor('#fdfdfd')
        x = np.arange(len(names)); w = 0.35
        ex_im = [metrics.get(s,{}).get('excess_im',  0)*100 for s in names]
        ex_sp = [metrics.get(s,{}).get('excess_spot',0)*100 for s in names]
        # 主超额（研报对标）放左柱，另一个放右柱
        if self.always_on:
            left_vals, left_lbl = ex_sp, '超额 vs 现货（研报对标）'
            right_vals,right_lbl= ex_im, '超额 vs IM多头'
            title_note = '研报3.2：基准=现货'
        else:
            left_vals, left_lbl = ex_im, '超额 vs IM多头（研报对标）'
            right_vals,right_lbl= ex_sp, '超额 vs 现货'
            title_note = '研报3.1：基准=IM多头'
        ax4.bar(x-w/2, left_vals,  width=w, color='#3498db', alpha=0.85, label=left_lbl)
        ax4.bar(x+w/2, right_vals, width=w, color='#e67e22', alpha=0.85, label=right_lbl)
        for i, v in enumerate(left_vals):
            ax4.text(i-w/2, v+(0.3 if v>=0 else -1.5), f'{v:.1f}%', ha='center', fontsize=7.5)
        ax4.set_xticks(x); ax4.set_xticklabels(names, fontsize=8, rotation=20)
        ax4.axhline(0, color='#7f8c8d', lw=0.8, ls='--')
        ax4.set_title(f'超额收益（总计，%）\n{title_note}', fontsize=10)
        ax4.legend(fontsize=7.5); ax4.grid(axis='y', alpha=0.2)

        fname = OUT_DIR / f'{file_pfx}_chart.png'
        fig.savefig(fname, dpi=130, bbox_inches='tight')
        plt.close(fig); print(f'  → {fname}')

    # ──────────────────────────────────────────────────────────
    #  主入口
    # ──────────────────────────────────────────────────────────

    def run(self):
        mode = '持续持仓（研报3.2）' if self.always_on else '择时入场（研报3.1+3.2）'
        print('='*60)
        print(f' s7.1  MO期权四大基础策略  |  {mode}')
        print(f' 滚动窗口={self.roll_win}日  滑点={self.slip}pt'
              + (f'  起始日={self.start_date.date()}' if self.start_date else '  起始日=全量'))
        print('='*60)

        snaps, fut = self.load_data()

        # ── 信号始终在全量数据上计算（保证252日窗口有足够历史） ──
        signal_df = self.compute_signal(snaps)

        # ── 如果设置了 start_date，策略回测只跑 start_date 之后 ──
        # 注意：initial_capital 用 start_date 当天的现货价，不是数据第一天
        if self.start_date:
            # 找 start_date 当天或之后第一个交易日
            valid_dates = [td for td in sorted(snaps.keys()) if td >= self.start_date]
            if not valid_dates:
                raise ValueError(f'start_date {self.start_date.date()} 超出数据范围')
            actual_start = valid_dates[0]
            snaps_bt = {td: snaps[td] for td in valid_dates}
            # 期货贴水收益率重新归零：用 start_date 之后的累计差值
            fut_from = fut[fut['trade_date'] >= actual_start].copy()
            if not fut_from.empty:
                base_cum = float(fut[fut['trade_date'] < actual_start]['cum_spread_profit_pct'].iloc[-1]
                                 if len(fut[fut['trade_date'] < actual_start]) > 0 else 0)
                fut_from = fut_from.copy()
                fut_from['cum_spread_profit_pct'] = fut_from['cum_spread_profit_pct'] - base_cum
            else:
                fut_from = fut[fut['trade_date'] >= actual_start].copy()
        else:
            actual_start = sorted(snaps.keys())[0]
            snaps_bt  = snaps
            fut_from  = fut

        trade_dates     = sorted(snaps_bt.keys())
        initial_capital = float(snaps_bt[trade_dates[0]]['index_close'].iloc[0])
        print(f'\n初始资本={initial_capital:.1f}点  '
              f'{trade_dates[0].date()}~{trade_dates[-1].date()}  {len(trade_dates)}日')

        print('[4/4] 构造基准净值...')
        bench = self._make_benchmark(snaps_bt, fut_from, initial_capital)
        sp_ret = bench['bench_spot'].iloc[-1]/initial_capital - 1
        im_ret = bench['bench_im'].iloc[-1]  /initial_capital - 1
        print(f'  现货总收益={sp_ret:+.2%}  IM多头总收益={im_ret:+.2%}')

        # ── 文件名前缀：含模式+起止日期，防止多次运行相互覆盖 ──
        mode_tag  = 'aon' if self.always_on else 'timing'
        date_tag  = f'{trade_dates[0].strftime("%Y%m%d")}_{trade_dates[-1].strftime("%Y%m%d")}'
        file_pfx  = f's7.1_{mode_tag}_{date_tag}'

        print('\n四大策略回测...')
        nav_dict: Dict[str,pd.DataFrame] = {}
        for s in self.STRATEGIES:
            print(f'  [{s}]')
            nd, td_ = self._run_strategy(s, signal_df, snaps_bt, initial_capital)
            nav_dict[s] = nd
            nd.to_csv(OUT_DIR/f'{file_pfx}_{s}_nav.csv',    index=False, encoding='utf-8-sig')
            td_.to_csv(OUT_DIR/f'{file_pfx}_{s}_trades.csv', index=False, encoding='utf-8-sig')

        metrics = {s: self._metrics(nav_dict[s], bench, initial_capital) for s in self.STRATEGIES}
        self._print_summary(metrics, bench, initial_capital)
        self._plot(nav_dict, signal_df, bench, metrics, initial_capital, file_pfx)
        signal_df.to_csv(OUT_DIR/f'{file_pfx}_signal.csv', index=False, encoding='utf-8-sig')
        print(f'  输出前缀: {file_pfx}')
        print('\n[完成]')
        return nav_dict, signal_df, metrics


# ──────────────────────────────────────────────────────────────
#  辅助
# ──────────────────────────────────────────────────────────────

def _make_leg(side: str, cp: str, row: pd.Series, px: float) -> dict:
    return {'side':side,'call_put':cp,'strike':float(row['strike_price']),
            'delivery_date':row['delivery_date'],'open_px':px}


# ──────────────────────────────────────────────────────────────
#  入口
# ──────────────────────────────────────────────────────────────

if __name__ == '__main__':

    # ── 模式A：2025年起 持续持仓（直接对标研报3.2） ─────────────
    # 研报测试区间 2025.1.1~2026.4.10，基准=现货
    # 我们数据截止2026-01-07，比研报少3个月（2026Q1）
    # ShortPut我们约+31% vs 研报+44.2%，差距来自那3个月
    print('\n【模式A：持续持仓 | 2025年起 | 对标研报3.2】')
    BacktestEngine(
        rolling_window=252, low_percentile=0.10, mid_percentile=0.50,
        bull_itm_pct=0.02, bull_otm_pct=0.05, short_put_itm_pct=0.05,
        cc_otm_pct=0.05, straddle_otm_pct=0.02,
        slippage=0.55, always_on=True,
        start_date='2025-01-01',
    ).run()

    # ── 模式B：全量持续持仓（含2022-2024熊市，看真实长周期） ────
    # 包含2022-2023大熊市，ShortPut等策略有大回撤，年化被拉低
    # 这是真实市场检验，研报没有展示这段
    print('\n【模式B：持续持仓 | 全量2022-2026 | 包含熊市】')
    BacktestEngine(
        rolling_window=252, low_percentile=0.10, mid_percentile=0.50,
        bull_itm_pct=0.02, bull_otm_pct=0.05, short_put_itm_pct=0.05,
        cc_otm_pct=0.05, straddle_otm_pct=0.02,
        slippage=0.55, always_on=True,
        start_date=None,
    ).run()

    # ── 模式C：全量择时入场（研报3.1+3.2联合，基准=IM多头） ────
    print('\n【模式C：择时入场 | 全量 | 研报3.1升贴水信号】')
    BacktestEngine(
        rolling_window=252, low_percentile=0.10, mid_percentile=0.50,
        bull_itm_pct=0.02, bull_otm_pct=0.05, short_put_itm_pct=0.05,
        cc_otm_pct=0.05, straddle_otm_pct=0.02,
        slippage=0.55, always_on=False,
        start_date=None,
    ).run()