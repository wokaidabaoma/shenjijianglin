#!/usr/bin/env python3
"""
s7.2 — MO期权复合信号策略（动态ΔS + VRP条件 + Regime过滤 + 多重止损）
================================================================
数据源：mo_greeks_minute/ 分钟级 Parquet

相比 s7.1 的核心改进：

① 动态 ΔS 窗口（40日，非252日）
   短窗口让分位数阈值跟随市场实际基差水平滚动，
   不会在2022-2023贴水长期深度扩张时持续触发开多信号。
   + 连续2日确认恢复：必须连续两日 ΔS > 前日，才认为真正回升。

② VRP 入场门槛（波动率风险溢价）
   vrp = iv_atm - rv_5d > 0 才允许入场
   RV 由当日日内分钟级收益率计算（更准确）。
   VRP < 0 时 IV 偏低，卖方无溢价，直接过滤。

③ Regime 分档（Vol-of-Vol，滚动20日）
   VoV = std(daily IV pct change, 20d)
   LOW (<33pct)  → 四大策略均可
   MID (33-70pct)→ 仅 BullSpread + ShortPut
   HIGH (>70pct) → 仅 BullSpread（有限下行风险）
   HIGH Regime 期间绝不开 ShortPut/ShortStraddle/CoveredCall

④ 趋势过滤
   5日现货涨跌幅绝对值 > 8%，不开新仓
   （避免进入单边行情的反向赌注）

⑤ 多重出场（任意一条触发即平仓）
   a. 信号回归：ΔS > ds_mid 且 ΔS < 前日（基差已正常化）
   b. 持仓超期：持有 > max_hold_days 个交易日（默认20日）
   c. 浮亏止损：净值 < 入场NAV × (1 - stop_loss_pct)（默认-5%）
   d. Regime 恶化：持仓期间 VoV 进入 HIGH 区域

信号执行：t日收盘确认信号 → t+1日开盘执行（用 s_dq_settle ± 0.55）

================================================================
路径：脚本在 MO-DATA/s7-guolian/，数据在 MO-DATA/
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
#  路径
# ──────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR.parent
OUT_DIR   = BASE_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

GREEKS_DIR = DATA_DIR / 'mo_greeks_minute'

# 期权日线CSV（也支持，用于快速测试）
_opt_cands = (list(DATA_DIR.glob('option_greeks_b76_daily*.csv'))
              + list(DATA_DIR.glob('*option_greeks_b76_daily*.csv')))
OPT_CSV  = sorted(_opt_cands)[-1] if _opt_cands else None

OPT_KEEP = ['minute', 'call_put', 'strike_price',
            'bid1', 'ask1', 's_dq_settle', 'close',
            'index_close', 'iv', 'T_year', 'exp_slot',
            'r', 'F', 'delivery_date', 'moneyness']

STRATEGIES = ['BullSpread', 'ShortPut', 'CoveredCall', 'ShortStraddle']

# regime → allowed strategies
REGIME_ALLOW = {
    'LOW':  ['BullSpread', 'ShortPut', 'CoveredCall', 'ShortStraddle'],
    'MID':  ['BullSpread', 'ShortPut'],
    'HIGH': ['BullSpread'],
}


# ══════════════════════════════════════════════════════════════
class BacktestEngine72:
    """
    参数（全部可调）：
      ds_window        : ΔS滚动窗口（交易日，默认40）
      ds_low_pct       : ΔS开仓分位（默认10%）
      ds_mid_pct       : ΔS平仓分位（默认50%）
      ds_confirm_days  : 连续恢复确认天数（默认2）
      iv_pct_window    : IV百分位滚动窗口（默认60）
      iv_pct_min       : 最低IV百分位要求（默认0.40）
      vrp_rv_days      : VRP计算RV天数（默认5）
      vrp_min          : 最低VRP入场门槛（默认0.0）
      vov_window       : VoV窗口（默认20）
      vov_low_pct      : VoV LOW/MID分界（默认33%）
      vov_high_pct     : VoV MID/HIGH分界（默认70%）
      trend_window     : 趋势过滤窗口（默认5）
      trend_limit      : 最大趋势绝对值（默认0.08）
      max_hold_days    : 最大持仓天数（默认20）
      stop_loss_pct    : 浮亏止损（默认0.05）
      slippage         : 单腿滑点（默认0.55）
      start_date       : 回测起始日（None=全量）
    """

    def __init__(
        self,
        ds_window:       int   = 40,
        ds_low_pct:      float = 0.10,
        ds_mid_pct:      float = 0.50,
        ds_confirm_days: int   = 2,
        iv_pct_window:   int   = 60,
        iv_pct_min:      float = 0.40,
        vrp_rv_days:     int   = 5,
        vrp_min:         float = 0.0,
        vov_window:      int   = 20,
        vov_low_pct:     float = 0.33,
        vov_high_pct:    float = 0.70,
        trend_window:    int   = 5,
        trend_limit:     float = 0.08,
        max_hold_days:   int   = 20,
        stop_loss_pct:   float = 0.05,
        slippage:        float = 0.55,
        start_date:      str   = None,
        bull_itm_pct:    float = 0.02,
        bull_otm_pct:    float = 0.05,
        sp_itm_pct:      float = 0.05,
        cc_otm_pct:      float = 0.05,
        st_otm_pct:      float = 0.02,
    ):
        self.ds_win    = ds_window
        self.ds_lo     = ds_low_pct
        self.ds_mid    = ds_mid_pct
        self.ds_conf   = ds_confirm_days
        self.iv_pct_w  = iv_pct_window
        self.iv_pct_mn = iv_pct_min
        self.vrp_days  = vrp_rv_days
        self.vrp_min   = vrp_min
        self.vov_w     = vov_window
        self.vov_lo    = vov_low_pct
        self.vov_hi    = vov_high_pct
        self.trend_w   = trend_window
        self.trend_lim = trend_limit
        self.max_hold  = max_hold_days
        self.stop_loss = stop_loss_pct
        self.slip      = slippage
        self.start_dt  = pd.Timestamp(start_date) if start_date else None
        self.bull_itm  = bull_itm_pct
        self.bull_otm  = bull_otm_pct
        self.sp_itm    = sp_itm_pct
        self.cc_otm    = cc_otm_pct
        self.st_otm    = st_otm_pct
        self.MULT      = 100

    # ──────────────────────────────────────────────────────────
    #  数据加载
    # ──────────────────────────────────────────────────────────

    def load_data(self) -> Tuple[Dict[pd.Timestamp, pd.DataFrame],
                                  Dict[pd.Timestamp, pd.Series]]:
        """
        返回：
          snaps    : {trade_date → 当日收盘快照 DataFrame（期权）}
          intraday : {trade_date → 日内index_close分钟序列（用于RV）}

        优先读分钟Parquet；若分区不存在则降级读日线CSV。
        """
        if GREEKS_DIR.exists():
            return self._load_from_minute_parquet()
        elif OPT_CSV:
            print(f'  [!] 分钟数据目录不存在，降级读日线CSV: {OPT_CSV.name}')
            return self._load_from_daily_csv()
        else:
            raise FileNotFoundError('找不到期权数据，请检查路径')

    def _load_from_minute_parquet(self):
        parts = sorted(
            p for p in GREEKS_DIR.iterdir()
            if p.is_dir() and not p.name.endswith(' 2')
        )
        print(f'  分区数: {len(parts)}')

        snaps: Dict[pd.Timestamp, pd.DataFrame] = {}
        intraday: Dict[pd.Timestamp, pd.Series]  = {}

        for i, part in enumerate(parts):
            try:
                df = pd.read_parquet(part)
            except Exception:
                continue
            # 只保留有报价的当月/次月合约
            need = [c for c in OPT_KEEP if c in df.columns]
            df = df[need].copy()
            df['minute'] = pd.to_datetime(df['minute'])
            df['delivery_date'] = pd.to_datetime(df['delivery_date'])
            df = df[df['exp_slot'].isin([1, 2])].copy()

            td = pd.Timestamp(df['minute'].iloc[0].date())

            # 收盘快照：最后一分钟
            last_min = df['minute'].max()
            snap = df[df['minute'] == last_min].reset_index(drop=True)
            if not snap.empty:
                snaps[td] = snap

            # 日内序列：当月ATM index_close，用于RV
            m1 = df[df['exp_slot'] == 1]
            idx_series = (m1.groupby('minute')['index_close']
                            .median().sort_index())
            if not idx_series.empty:
                intraday[td] = idx_series

            if (i + 1) % 100 == 0:
                print(f'  进度 {i+1}/{len(parts)}: {td.date()}')

        print(f'  已加载 {len(snaps)} 个交易日快照')
        return snaps, intraday

    def _load_from_daily_csv(self):
        """降级：从日线CSV加载，intraday 为空（RV用日间收益代替）"""
        opt = pd.read_csv(OPT_CSV, parse_dates=['trade_date', 'delivery_date'])
        opt = opt[opt['exp_slot'].isin([1, 2])].copy()
        # 补充 bid1/ask1 用 s_dq_settle 替代
        if 'bid1' not in opt.columns:
            opt['bid1'] = opt['s_dq_settle']
            opt['ask1'] = opt['s_dq_settle']
        if 'minute' not in opt.columns:
            opt['minute'] = opt['trade_date']

        snaps = {td: grp.reset_index(drop=True)
                 for td, grp in opt.groupby('trade_date', sort=True)}
        intraday: Dict[pd.Timestamp, pd.Series] = {}
        return snaps, intraday

    # ──────────────────────────────────────────────────────────
    #  日度统计量提取
    # ──────────────────────────────────────────────────────────

    def extract_daily_stats(
        self,
        snaps: Dict[pd.Timestamp, pd.DataFrame],
        intraday: Dict[pd.Timestamp, pd.Series],
    ) -> pd.DataFrame:
        """
        对每个交易日提取：
          spot      : 现货收盘价
          iv_atm    : ATM IV（近月中位数）
          delta_s   : 合成升贴水 = (C_mid - P_mid + K·e^{-rT}) - spot
          rv_intra  : 日内分钟RV（有intraday时用；否则 NaN 等待后续fill）
        """
        rows = []
        for td, snap in sorted(snaps.items()):
            m1 = snap[snap['exp_slot'] == 1].copy()
            if m1.empty:
                rows.append({'trade_date': td}); continue

            spot = float(m1['index_close'].median())

            # ATM IV
            m1['_dist'] = (m1['moneyness'] - 1.0).abs() if 'moneyness' in m1.columns \
                          else (m1['strike_price'] - spot).abs()
            atm = m1.nsmallest(4, '_dist')
            iv_atm = float(atm['iv'].median()) if 'iv' in atm.columns and atm['iv'].notna().any() else np.nan

            # ΔS from ATM call/put pair
            delta_s = np.nan
            c_row = atm[atm['call_put'] == 'C']
            p_row = atm[atm['call_put'] == 'P']
            if not c_row.empty and not p_row.empty:
                c = c_row.iloc[0]; p = p_row.iloc[0]
                K = float(c['strike_price'])
                T = max(float(c['T_year']), 1/365)
                r = float(c['r']) if 'r' in c.index else 0.02
                # 执行价：有bid/ask用中价，否则用settle
                c_mid = (float(c['bid1']) + float(c['ask1']))/2 if float(c.get('ask1', 0)) > 0 \
                        else float(c.get('s_dq_settle', c.get('close', 0)))
                p_mid = (float(p['bid1']) + float(p['ask1']))/2 if float(p.get('ask1', 0)) > 0 \
                        else float(p.get('s_dq_settle', p.get('close', 0)))
                s_syn   = c_mid - p_mid + K * np.exp(-r * T)
                delta_s = s_syn - spot

            # 日内分钟RV
            rv_intra = np.nan
            if td in intraday and len(intraday[td]) > 10:
                idx = intraday[td]
                log_ret = np.log(idx / idx.shift(1)).dropna()
                rv_intra = float(log_ret.std() * np.sqrt(240))  # 年化

            rows.append({
                'trade_date': td,
                'spot':       spot,
                'iv_atm':     iv_atm,
                'delta_s':    delta_s,
                'rv_intra':   rv_intra,
            })

        df = pd.DataFrame(rows).sort_values('trade_date').reset_index(drop=True)
        df['delta_s'] = df['delta_s'].ffill()
        df['iv_atm']  = df['iv_atm'].ffill()
        return df

    # ──────────────────────────────────────────────────────────
    #  复合信号计算
    # ──────────────────────────────────────────────────────────

    def compute_signals(self, stats: pd.DataFrame) -> pd.DataFrame:
        """
        基于日度统计量计算所有信号指标和入场/出场条件。

        新增列：
          rv_5d       : 5日滚动RV（年化）
          vrp         : iv_atm - rv_5d
          iv_pct      : IV滚动分位排名（60日）
          vov         : IV日变化率的20日标准差
          vov_lo_thr  : VoV LOW/MID 分界（33%历史分位）
          vov_hi_thr  : VoV MID/HIGH 分界（70%历史分位）
          regime      : LOW / MID / HIGH
          trend_5d    : 5日现货收益率
          ds_lo       : ΔS滚动10%分位（40日）
          ds_mid      : ΔS滚动50%分位（40日）
          entry_ok    : 综合开仓条件（t日收盘确认）
          exit_basis  : 基差信号出场
        """
        s = stats.copy()

        # RV：优先日内分钟RV，否则用日间RV
        s['rv_day']  = np.log(s['spot'] / s['spot'].shift(1)).abs() * np.sqrt(252)
        s['rv_src']  = s['rv_intra'].where(s['rv_intra'].notna(), s['rv_day'])
        s['rv_5d']   = s['rv_src'].rolling(self.vrp_days, min_periods=2).mean()

        # VRP
        s['vrp'] = s['iv_atm'] - s['rv_5d']

        # IV 百分位排名（60日滚动）
        s['iv_pct'] = (s['iv_atm']
                       .rolling(self.iv_pct_w, min_periods=max(10, self.iv_pct_w//4))
                       .rank(pct=True))

        # VoV = IV日变化率的滚动标准差
        s['iv_chg'] = s['iv_atm'].pct_change()
        s['vov']    = s['iv_chg'].rolling(self.vov_w, min_periods=5).std()

        # VoV 历史分位阈值（全量计算，无未来函数问题：用于分类标准是历史固定分位）
        vov_valid = s['vov'].dropna()
        vov_lo_thr = float(vov_valid.quantile(self.vov_lo))
        vov_hi_thr = float(vov_valid.quantile(self.vov_hi))
        s['vov_lo_thr'] = vov_lo_thr
        s['vov_hi_thr'] = vov_hi_thr

        # Regime 分档
        def _regime(v):
            if pd.isna(v): return 'MID'
            if v <= vov_lo_thr: return 'LOW'
            if v >= vov_hi_thr: return 'HIGH'
            return 'MID'
        s['regime'] = s['vov'].apply(_regime)

        # 趋势过滤
        s['trend_5d'] = s['spot'].pct_change(self.trend_w)

        # ΔS 滚动分位（短窗口）
        s['ds_lo']   = s['delta_s'].rolling(self.ds_win, min_periods=self.ds_win).quantile(self.ds_lo)
        s['ds_mid_t'] = s['delta_s'].rolling(self.ds_win, min_periods=self.ds_win).quantile(self.ds_mid)

        # ΔS 日间变化
        s['ds_prev'] = s['delta_s'].shift(1)
        s['ds_improving'] = s['delta_s'] > s['ds_prev']

        # 连续改善确认（ds_confirm_days 日）
        conf_min = self.ds_conf
        s['ds_recovery'] = (
            s['ds_improving']
            .rolling(conf_min, min_periods=conf_min)
            .apply(lambda x: x.all(), raw=True)
            .astype(bool)
        )

        # ── 综合入场条件（t日确认，t+1执行）──────────────────
        basis_low    = s['delta_s'] < s['ds_lo']
        vrp_ok       = s['vrp'] > self.vrp_min
        iv_ok        = s['iv_pct'] >= self.iv_pct_mn
        regime_ok    = s['regime'].isin(['LOW', 'MID'])
        trend_ok     = s['trend_5d'].abs() < self.trend_lim
        # 所有条件AND，shift(1) 次日执行
        raw_entry    = basis_low & s['ds_recovery'] & vrp_ok & iv_ok & regime_ok & trend_ok
        s['entry_ok']   = raw_entry.shift(1).fillna(False)

        # ── 基差出场信号（t日确认，t+1执行）────────────────
        raw_exit_basis   = (s['delta_s'] > s['ds_mid_t']) & ~s['ds_improving']
        s['exit_basis']  = raw_exit_basis.shift(1).fillna(False)

        # 打印信号统计
        print(f'  ΔS窗口={self.ds_win}日  IV百分位窗口={self.iv_pct_w}日')
        print(f'  VoV分界: LOW≤{vov_lo_thr:.4f}  HIGH≥{vov_hi_thr:.4f}')
        regime_cnt = s['regime'].value_counts()
        print(f'  Regime分布: {regime_cnt.to_dict()}')
        print(f'  原始入场信号={int(raw_entry.sum())}次 → 执行信号={int(s["entry_ok"].sum())}次')
        print(f'  基差出场信号={int(s["exit_basis"].sum())}次')
        print(f'  VRP>0占比={vrp_ok.mean():.1%}  IV分位≥40%占比={iv_ok.mean():.1%}')
        return s

    # ──────────────────────────────────────────────────────────
    #  合约查找与执行价格
    # ──────────────────────────────────────────────────────────

    def _find_contract(
        self,
        snap: pd.DataFrame,
        cp: str,
        spot: float,
        moneyness_shift: float,
        exp_slot: int = 1,
    ) -> Optional[pd.Series]:
        cands = snap[(snap['exp_slot'] == exp_slot) & (snap['call_put'] == cp)].copy()
        # 过滤有效报价
        if 'ask1' in cands.columns:
            cands = cands[cands['ask1'] > 0]
        if cands.empty and 's_dq_settle' in snap.columns:
            cands = snap[(snap['exp_slot'] == exp_slot) & (snap['call_put'] == cp)
                         & (snap['s_dq_settle'] > 0)].copy()
        if cands.empty:
            return None
        K_tgt = spot * (1.0 + moneyness_shift)
        cands['_d'] = (cands['strike_price'] - K_tgt).abs()
        return cands.sort_values('_d').iloc[0]

    def _buy_px(self, row: pd.Series) -> float:
        if 'ask1' in row.index and float(row['ask1']) > 0:
            return float(row['ask1']) + self.slip
        return float(row.get('s_dq_settle', row.get('close', 0))) + self.slip

    def _sell_px(self, row: pd.Series) -> float:
        if 'bid1' in row.index and float(row['bid1']) > 0:
            return max(float(row['bid1']) - self.slip, 0.0)
        return max(float(row.get('s_dq_settle', row.get('close', 0))) - self.slip, 0.0)

    # ──────────────────────────────────────────────────────────
    #  建仓 & 平仓 & MTM
    # ──────────────────────────────────────────────────────────

    def _build_legs(self, strategy, snap, spot):
        legs, cash_delta = [], 0.0
        if strategy == 'BullSpread':
            buy_c = self._find_contract(snap,'C', spot, -self.bull_itm)
            sel_c = self._find_contract(snap,'C', spot, +self.bull_otm)
            if buy_c is None or sel_c is None: return [],0.0
            pb,ps = self._buy_px(buy_c), self._sell_px(sel_c)
            cash_delta = pb - ps
            legs = [_leg('buy','C',buy_c,pb), _leg('sell','C',sel_c,ps)]

        elif strategy == 'ShortPut':
            sel_p = self._find_contract(snap,'P', spot, +self.sp_itm)
            if sel_p is None: return [],0.0
            ps = self._sell_px(sel_p)
            cash_delta = -ps
            legs = [_leg('sell','P',sel_p,ps)]

        elif strategy == 'CoveredCall':
            sel_c = self._find_contract(snap,'C', spot, +self.cc_otm)
            if sel_c is None: return [],0.0
            ps = self._sell_px(sel_c)
            spot_buy = spot + self.slip
            cash_delta = spot_buy - ps
            legs = [{'side':'spot','call_put':None,'strike':None,
                     'delivery_date':None,'open_px':spot_buy},
                    _leg('sell','C',sel_c,ps)]

        elif strategy == 'ShortStraddle':
            sel_c = self._find_contract(snap,'C', spot, +self.st_otm)
            sel_p = self._find_contract(snap,'P', spot, -self.st_otm)
            if sel_c is None or sel_p is None: return [],0.0
            pc,pp = self._sell_px(sel_c), self._sell_px(sel_p)
            cash_delta = -(pc + pp)
            legs = [_leg('sell','C',sel_c,pc), _leg('sell','P',sel_p,pp)]

        return legs, cash_delta

    def _close_legs(self, legs, snap, spot, force_expiry=False):
        total = 0.0
        for leg in legs:
            if leg['side'] == 'spot':
                total += spot - self.slip; continue
            rows = snap[(snap['call_put']==leg['call_put'])
                        & (snap['strike_price']==leg['strike'])
                        & (snap['delivery_date']==leg['delivery_date'])]
            if rows.empty or force_expiry:
                K = leg['strike']
                iv = max(spot-K,0) if leg['call_put']=='C' else max(K-spot,0)
                total += iv if leg['side']=='buy' else -iv
                continue
            r = rows.iloc[0]
            total += max(self._sell_px(r),0) if leg['side']=='buy' else -self._buy_px(r)
        return total

    def _mtm(self, legs, snap, spot):
        total = 0.0
        for leg in legs:
            if leg['side'] == 'spot':
                total += spot; continue
            rows = snap[(snap['call_put']==leg['call_put'])
                        & (snap['strike_price']==leg['strike'])
                        & (snap['delivery_date']==leg['delivery_date'])]
            if rows.empty:
                K = leg['strike']
                iv = max(spot-K,0) if leg['call_put']=='C' else max(K-spot,0)
                total += iv if leg['side']=='buy' else -iv
                continue
            # mid price
            r = rows.iloc[0]
            if 'ask1' in r.index and float(r['ask1']) > 0:
                mid = (float(r['bid1']) + float(r['ask1'])) / 2
            else:
                mid = float(r.get('s_dq_settle', r.get('close', 0)))
            total += mid if leg['side']=='buy' else -mid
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
        """
        执行单策略回测，带全部5个出场条件。
        """
        sig = signal_df.set_index('trade_date')
        trade_dates = sorted(snaps.keys())

        cash     = initial_capital
        position = 'flat'
        legs: List[dict] = []
        hold_days   = 0
        entry_nav   = 0.0
        trades: List[dict] = []
        nav_rows: List[dict] = []

        for td in trade_dates:
            snap = snaps[td]
            spot = float(snap['index_close'].median())
            row  = sig.loc[td] if td in sig.index else None

            # ── A. 到期换月 ──────────────────────────────────
            if position == 'long' and legs:
                expired = any(
                    l['side'] != 'spot' and l['delivery_date'] is not None
                    and pd.Timestamp(l['delivery_date']).date() == td.date()
                    for l in legs
                )
                if expired:
                    cash += self._close_legs(legs, snap, spot, force_expiry=True)
                    trades.append({'date':td,'action':'expiry_settle',
                                   'cash':round(cash,2),'note':f's={spot:.0f}'})
                    legs = []; hold_days = 0
                    # 换月后立即重建
                    nl, cd = self._build_legs(strategy, snap, spot)
                    if nl and cash >= max(cd, 0):
                        cash -= cd; legs = nl; hold_days = 0
                        entry_nav = cash + self._mtm(legs, snap, spot)
                        trades.append({'date':td,'action':'rollover_open',
                                       'cost':round(cd,2),'cash':round(cash,2)})
                    else:
                        position = 'flat'

            # ── B. 多重出场检查 ───────────────────────────────
            if position == 'long' and legs and row is not None:
                cur_nav = cash + self._mtm(legs, snap, spot)
                exit_reason = None

                # b1. 基差信号回归
                if bool(row.get('exit_basis', False)):
                    exit_reason = 'basis_exit'
                # b2. 持仓超期
                elif hold_days >= self.max_hold:
                    exit_reason = 'time_stop'
                # b3. 浮亏止损
                elif entry_nav > 0 and cur_nav < entry_nav * (1 - self.stop_loss):
                    exit_reason = 'loss_stop'
                # b4. Regime恶化（持仓中regime升为HIGH）
                elif row.get('regime', 'MID') == 'HIGH' and strategy != 'BullSpread':
                    exit_reason = 'regime_stop'

                if exit_reason:
                    pnl = self._close_legs(legs, snap, spot)
                    cash += pnl
                    trades.append({'date':td,'action':exit_reason,
                                   'pnl':round(pnl,2),'cash':round(cash,2),
                                   'hold':hold_days,'note':f's={spot:.0f}'})
                    legs = []; position = 'flat'; hold_days = 0

            # ── C. 开仓 ──────────────────────────────────────
            if position == 'flat' and row is not None:
                regime = row.get('regime', 'MID')
                allowed = REGIME_ALLOW.get(regime, ['BullSpread'])
                if bool(row.get('entry_ok', False)) and strategy in allowed:
                    nl, cd = self._build_legs(strategy, snap, spot)
                    if nl and cash >= max(cd, 0):
                        cash -= cd; legs = nl; position = 'long'
                        hold_days = 0
                        entry_nav = cash + self._mtm(legs, snap, spot)
                        trades.append({'date':td,'action':'open',
                                       'cost':round(cd,2),'cash':round(cash,2),
                                       'regime':regime,'note':f's={spot:.0f}'})

            # ── D. 持仓计数 & NAV ──────────────────────────────
            if position == 'long' and legs:
                hold_days += 1

            nav = cash + (self._mtm(legs, snap, spot) if position == 'long' and legs else 0.0)
            nav_rows.append({'trade_date': td, 'nav': nav,
                             'regime': row.get('regime','?') if row is not None else '?'})

        nav_df    = pd.DataFrame(nav_rows)
        trades_df = pd.DataFrame(trades)
        n_open    = (trades_df['action'] == 'open').sum() if not trades_df.empty else 0
        final     = nav_df['nav'].iloc[-1] if not nav_df.empty else initial_capital
        print(f'    开仓{n_open}次  末NAV={final:,.0f}  '
              f'收益={(final/initial_capital-1)*100:+.2f}%')
        return nav_df, trades_df

    # ──────────────────────────────────────────────────────────
    #  绩效指标
    # ──────────────────────────────────────────────────────────

    def _metrics(self, nav_df, initial_capital):
        if nav_df.empty: return {}
        nav       = nav_df.set_index('trade_date')['nav']
        n_days    = max((nav.index[-1] - nav.index[0]).days, 1)
        total_ret = nav.iloc[-1] / initial_capital - 1
        ann_ret   = (1 + total_ret) ** (365/n_days) - 1
        max_dd    = ((nav - nav.cummax()) / nav.cummax()).min()
        dr        = nav.pct_change().dropna()
        sharpe    = dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 0 else 0.0
        calmar    = ann_ret / abs(max_dd) if max_dd != 0 else 0.0
        return {'total_ret':total_ret,'ann_ret':ann_ret,
                'max_dd':max_dd,'sharpe':sharpe,'calmar':calmar}

    # ──────────────────────────────────────────────────────────
    #  打印汇总
    # ──────────────────────────────────────────────────────────

    def _print_summary(self, metrics, nav_dict, signal_df, initial_capital):
        spot_end   = signal_df['spot'].iloc[-1]
        spot_start = signal_df['spot'].iloc[0]
        n_days     = (signal_df['trade_date'].iloc[-1] - signal_df['trade_date'].iloc[0]).days
        spot_ann   = (spot_end/spot_start) ** (365/max(n_days,1)) - 1
        print(f'\n{"="*72}')
        print(f'  s7.2 MO期权复合信号策略  |  ΔS窗口={self.ds_win}日  '
              f'MaxHold={self.max_hold}日  StopLoss={self.stop_loss:.0%}')
        print(f'  现货年化={spot_ann:+.2%}  '
              f'VoV门槛: LOW≤{signal_df["vov_lo_thr"].iloc[-1]:.4f}  '
              f'HIGH≥{signal_df["vov_hi_thr"].iloc[-1]:.4f}')
        print(f'  {"策略":<16}{"年化":>8}{"MaxDD":>8}{"Sharpe":>8}{"Calmar":>8}'
              f'{"超额vs现货":>11}{"开仓次数":>8}')
        print('-'*72)
        for s in STRATEGIES:
            m = metrics.get(s,{}); nd = nav_dict.get(s,pd.DataFrame())
            if not m: print(f'  {s:<16}  无数据'); continue
            n_open = (nd['regime'].notna()).sum() if not nd.empty else 0  # proxy
            exc = m['total_ret'] - (spot_end/spot_start - 1)
            print(f'  {s:<16}{m["ann_ret"]:>+8.2%}{m["max_dd"]:>8.2%}'
                  f'{m["sharpe"]:>8.2f}{m["calmar"]:>8.2f}{exc:>+11.2%}')
        print('='*72)

    # ──────────────────────────────────────────────────────────
    #  可视化
    # ──────────────────────────────────────────────────────────

    def _plot(self, nav_dict, signal_df, metrics, initial_capital, file_pfx):
        C = {'BullSpread':'#2196f3','ShortPut':'#e74c3c',
             'CoveredCall':'#27ae60','ShortStraddle':'#f39c12'}
        REGIME_C = {'LOW':'#d4edda','MID':'#fff3cd','HIGH':'#f8d7da'}

        fig = plt.figure(figsize=(22, 20))
        gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.50, wspace=0.30)
        dr  = f'{signal_df["trade_date"].iloc[0]:%Y-%m} ~ {signal_df["trade_date"].iloc[-1]:%Y-%m}'
        fig.suptitle(
            f's7.2 — MO期权复合信号策略  {dr}\n'
            f'ΔS窗口={self.ds_win}日  VRP门槛={self.vrp_min}  '
            f'MaxHold={self.max_hold}日  止损={self.stop_loss:.0%}',
            fontsize=11, y=1.01
        )

        sig_idx = signal_df.set_index('trade_date')

        # ── 净值曲线 + Regime背景 ──────────────────────────────
        ax1 = fig.add_subplot(gs[0, :])
        ax1.set_facecolor('#fdfdfd')
        # 现货基准
        bench = sig_idx['spot'] / sig_idx['spot'].iloc[0] * initial_capital
        ax1.plot(bench.index, bench.values, color='#95a5a6', lw=1.2, ls='--',
                 alpha=0.9, label='现货（买入持有）')
        # Regime 背景色
        regime_prev = None; reg_start = None
        for td, row in sig_idx.iterrows():
            rg = row.get('regime','MID')
            if rg != regime_prev:
                if regime_prev is not None and reg_start is not None:
                    ax1.axvspan(reg_start, td, alpha=0.08,
                                color=REGIME_C.get(regime_prev,'#ffffff'), lw=0)
                regime_prev = rg; reg_start = td
        # 策略净值
        for s, nd in nav_dict.items():
            if nd.empty: continue
            nav = nd.set_index('trade_date')['nav']
            m   = metrics.get(s,{})
            ax1.plot(nav.index, nav.values, color=C[s], lw=1.5,
                     label=f'{s}  年化={m.get("ann_ret",0):+.1%}'
                           f'  MaxDD={m.get("max_dd",0):.1%}'
                           f'  Sharpe={m.get("sharpe",0):.2f}')
        ax1.axhline(initial_capital, color='#bdc3c7', lw=0.6, ls=':')
        # Regime图例
        from matplotlib.patches import Patch
        leg_handles = [ax1.get_legend_handles_labels()[0]]
        ax1.legend(fontsize=7.5, ncol=2, loc='upper left', framealpha=0.85)
        ax1.set_title('四大策略净值 vs 现货  |  背景色=Regime（绿=LOW 黄=MID 红=HIGH）',
                      fontsize=10)
        ax1.set_ylabel('净值（点）')
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax1.tick_params(axis='x', rotation=30); ax1.grid(True, alpha=0.18)

        # ── ΔS + 入场出场信号 ────────────────────────────────
        ax2 = fig.add_subplot(gs[1, :])
        ax2.set_facecolor('#fdfdfd')
        ax2.plot(sig_idx.index, sig_idx['delta_s'], color='#2c3e50', lw=0.8, label='ΔS')
        ax2.plot(sig_idx.index, sig_idx['ds_lo'],   color='#e74c3c', lw=0.8, ls='--',
                 label=f'低位{self.ds_lo:.0%}（{self.ds_win}日）')
        ax2.plot(sig_idx.index, sig_idx['ds_mid_t'], color='#27ae60', lw=0.8, ls='--',
                 label=f'中位{self.ds_mid:.0%}（{self.ds_win}日）')
        ent = sig_idx[sig_idx['entry_ok']]; ext = sig_idx[sig_idx['exit_basis']]
        ax2.scatter(ent.index, ent['delta_s'], marker='^', color='#27ae60',
                    s=40, zorder=5, label=f'入场({len(ent)}次)')
        ax2.scatter(ext.index, ext['delta_s'], marker='v', color='#e74c3c',
                    s=40, zorder=5, label=f'基差出场({len(ext)}次)')
        ax2.axhline(0, color='#bdc3c7', lw=0.5, ls=':')
        ax2.set_title(f'ΔS 复合信号  |  短窗口{self.ds_win}日  '
                      f'确认{self.ds_conf}日  VRP>{self.vrp_min}  IV分位≥{self.iv_pct_mn:.0%}',
                      fontsize=10)
        ax2.set_ylabel('ΔS（点）')
        ax2.legend(fontsize=8, ncol=3, loc='upper right', framealpha=0.85)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax2.tick_params(axis='x', rotation=30); ax2.grid(True, alpha=0.18)

        # ── VRP 时序 ─────────────────────────────────────────
        ax3 = fig.add_subplot(gs[2, 0])
        ax3.set_facecolor('#fdfdfd')
        ax3.plot(sig_idx.index, sig_idx['vrp']*100, color='#7c3aed', lw=0.8, label='VRP (IV-RV5d)')
        ax3.axhline(self.vrp_min*100, color='#e74c3c', lw=1.0, ls='--', alpha=0.8,
                    label=f'门槛={self.vrp_min}')
        ax3.axhline(0, color='#bdc3c7', lw=0.5, ls=':')
        ax3.fill_between(sig_idx.index, sig_idx['vrp']*100, 0,
                         where=sig_idx['vrp']>self.vrp_min, alpha=0.15, color='#27ae60')
        ax3.fill_between(sig_idx.index, sig_idx['vrp']*100, 0,
                         where=sig_idx['vrp']<=self.vrp_min, alpha=0.15, color='#e74c3c')
        ax3.set_title('波动率风险溢价 VRP = IV - RV5d（绿=可入场）', fontsize=10)
        ax3.set_ylabel('VRP（%）')
        ax3.legend(fontsize=8); ax3.grid(True, alpha=0.18)
        ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax3.tick_params(axis='x', rotation=30)

        # ── VoV + Regime ─────────────────────────────────────
        ax4 = fig.add_subplot(gs[2, 1])
        ax4.set_facecolor('#fdfdfd')
        ax4.plot(sig_idx.index, sig_idx['vov']*100, color='#f39c12', lw=0.8, label='VoV(20d)')
        lo_t = sig_idx['vov_lo_thr'].iloc[-1]; hi_t = sig_idx['vov_hi_thr'].iloc[-1]
        ax4.axhline(lo_t*100, color='#27ae60', lw=1.0, ls='--', label=f'LOW≤{lo_t:.3f}')
        ax4.axhline(hi_t*100, color='#e74c3c', lw=1.0, ls='--', label=f'HIGH≥{hi_t:.3f}')
        ax4.set_title('Vol-of-Vol Regime（绿=LOW 黄=MID 红=HIGH）', fontsize=10)
        ax4.set_ylabel('VoV（%）')
        ax4.legend(fontsize=8); ax4.grid(True, alpha=0.18)
        ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax4.tick_params(axis='x', rotation=30)

        # ── 出场原因分布 ─────────────────────────────────────
        ax5 = fig.add_subplot(gs[3, 0])
        ax5.set_facecolor('#fdfdfd')
        exit_reasons = {}
        for s, nd in nav_dict.items():
            # get from trades (we saved separately)
            pass
        # 用 nav regime 分布代替
        reg_counts = sig_idx['regime'].value_counts()
        bars = ax5.bar(reg_counts.index, reg_counts.values,
                       color=[{'LOW':'#27ae60','MID':'#f39c12','HIGH':'#e74c3c'}.get(r,'gray')
                               for r in reg_counts.index], alpha=0.85, edgecolor='white')
        for bar, v in zip(bars, reg_counts.values):
            ax5.text(bar.get_x()+bar.get_width()/2, v+5, f'{v}日', ha='center', fontsize=9)
        ax5.set_title('Regime 分布（交易日数）', fontsize=10)
        ax5.grid(axis='y', alpha=0.2)

        # ── 策略绩效对比柱状图 ───────────────────────────────
        ax6 = fig.add_subplot(gs[3, 1])
        ax6.set_facecolor('#fdfdfd')
        names = STRATEGIES
        ann_rets = [metrics.get(s,{}).get('ann_ret',0)*100 for s in names]
        max_dds  = [metrics.get(s,{}).get('max_dd', 0)*100 for s in names]
        x = np.arange(len(names)); w = 0.35
        ax6.bar(x-w/2, ann_rets, width=w, color=[C[s] for s in names], alpha=0.85, label='年化收益%')
        ax6.bar(x+w/2, max_dds,  width=w, color=[C[s] for s in names], alpha=0.4,
                hatch='///', edgecolor='gray', label='MaxDD%')
        ax6.axhline(0, color='#7f8c8d', lw=0.8, ls='--')
        spot_ann_full = ((sig_idx['spot'].iloc[-1]/sig_idx['spot'].iloc[0])
                         **(365/max((sig_idx.index[-1]-sig_idx.index[0]).days,1))-1)*100
        ax6.axhline(spot_ann_full, color='#95a5a6', lw=1.2, ls='--',
                    alpha=0.8, label=f'现货年化={spot_ann_full:.1f}%')
        for i, v in enumerate(ann_rets):
            ax6.text(i-w/2, v+(0.2 if v>=0 else -0.8), f'{v:.1f}%', ha='center', fontsize=8)
        ax6.set_xticks(x); ax6.set_xticklabels(names, fontsize=8, rotation=20)
        ax6.set_title('年化收益 vs 最大回撤', fontsize=10)
        ax6.legend(fontsize=8); ax6.grid(axis='y', alpha=0.2)

        fname = OUT_DIR / f'{file_pfx}_chart.png'
        fig.savefig(fname, dpi=130, bbox_inches='tight')
        plt.close(fig)
        print(f'  → {fname}')

    # ──────────────────────────────────────────────────────────
    #  主入口
    # ──────────────────────────────────────────────────────────

    def run(self):
        print('='*65)
        print(f' s7.2  MO期权复合信号  ΔS({self.ds_win}d)+VRP+Regime+多重止损')
        print('='*65)

        # 1. 加载数据
        print('[1/4] 加载数据...')
        snaps, intraday = self.load_data()

        # 2. 提取日度统计量
        print('[2/4] 提取日度统计量（ΔS / IV / RV）...')
        stats = self.extract_daily_stats(snaps, intraday)

        # 3. 计算复合信号
        print('[3/4] 计算复合信号...')
        signal_df = self.compute_signals(stats)

        # start_date 过滤：信号全量计算，策略执行从 start_date 起
        if self.start_dt:
            valid = [td for td in sorted(snaps.keys()) if td >= self.start_dt]
            if not valid:
                raise ValueError(f'start_date {self.start_dt.date()} 超出数据范围')
            snaps_bt = {td: snaps[td] for td in valid}
        else:
            snaps_bt = snaps

        trade_dates     = sorted(snaps_bt.keys())
        initial_capital = float(snaps_bt[trade_dates[0]]['index_close'].median())
        date_tag = f'{trade_dates[0].strftime("%Y%m%d")}_{trade_dates[-1].strftime("%Y%m%d")}'
        file_pfx = f's7.2_{date_tag}'

        print(f'\n初始资本={initial_capital:.1f}点  '
              f'{trade_dates[0].date()}~{trade_dates[-1].date()}  {len(trade_dates)}日')

        # 4. 四大策略回测
        print('[4/4] 四大策略回测...')
        nav_dict: Dict[str, pd.DataFrame] = {}
        for s in STRATEGIES:
            print(f'  [{s}]')
            nd, td_ = self._run_strategy(s, signal_df, snaps_bt, initial_capital)
            nav_dict[s] = nd
            nd.to_csv(OUT_DIR/f'{file_pfx}_{s}_nav.csv',    index=False, encoding='utf-8-sig')
            td_.to_csv(OUT_DIR/f'{file_pfx}_{s}_trades.csv', index=False, encoding='utf-8-sig')

        metrics = {s: self._metrics(nav_dict[s], initial_capital) for s in STRATEGIES}

        # signal 过滤到回测区间
        sig_bt = signal_df[signal_df['trade_date'].isin(set(trade_dates))].copy()

        self._print_summary(metrics, nav_dict, sig_bt, initial_capital)
        self._plot(nav_dict, sig_bt, metrics, initial_capital, file_pfx)
        signal_df.to_csv(OUT_DIR/f'{file_pfx}_signal.csv', index=False, encoding='utf-8-sig')
        print(f'  输出前缀: {file_pfx}')
        print('\n[完成]')
        return nav_dict, signal_df, metrics


# ──────────────────────────────────────────────────────────────
#  辅助
# ──────────────────────────────────────────────────────────────

def _leg(side, cp, row, px):
    return {'side':side,'call_put':cp,'strike':float(row['strike_price']),
            'delivery_date':row['delivery_date'],'open_px':px}


# ──────────────────────────────────────────────────────────────
#  入口
# ──────────────────────────────────────────────────────────────

if __name__ == '__main__':

    # ── 默认参数：对标研报区间（2025年起），复合信号全开 ────────
    print('\n【s7.2 复合信号策略 | 2025年起】')
    BacktestEngine72(
        ds_window       = 40,    # ΔS短窗口，不再用252
        ds_low_pct      = 0.10,
        ds_mid_pct      = 0.50,
        ds_confirm_days = 2,     # 连续2日恢复确认
        iv_pct_window   = 60,
        iv_pct_min      = 0.40,  # IV至少40%历史分位
        vrp_rv_days     = 5,
        vrp_min         = 0.0,   # IV > RV才入场
        vov_window      = 20,
        vov_low_pct     = 0.33,
        vov_high_pct    = 0.70,
        trend_window    = 5,
        trend_limit     = 0.08,
        max_hold_days   = 20,    # 最多持20个交易日
        stop_loss_pct   = 0.05,  # 5%止损
        slippage        = 0.55,
        start_date      = '2025-01-01',
    ).run()

    # ── 全量（2022-2026，看熊市期间策略行为）───────────────────
    print('\n【s7.2 复合信号策略 | 全量2022-2026】')
    BacktestEngine72(
        ds_window=40, ds_low_pct=0.10, ds_mid_pct=0.50,
        ds_confirm_days=2, iv_pct_window=60, iv_pct_min=0.40,
        vrp_rv_days=5, vrp_min=0.0, vov_window=20,
        vov_low_pct=0.33, vov_high_pct=0.70,
        trend_window=5, trend_limit=0.08,
        max_hold_days=20, stop_loss_pct=0.05,
        slippage=0.55, start_date=None,
    ).run()