"""定位问卷表格的横竖网格线。

问卷版式固定为 11 条横线 x 15 条竖线，围出 10 行 x 14 列的表格：
    列 0  序号
    列 1  评价指标
    列 2..11  分值 10,9,8,7,6,5,4,3,2,1
    列 12 小计（不读）
    列 13 备注（不读）
    行 0  项目名称 / 审计组长 / 组长助手 / 备注
    行 1  评价等级
    行 2  序号 / 评价指标 / 等级名
    行 3  分值表头
    行 4..8  五个评价指标
    行 9  总体评分（不读，手写内容一律忽略）

先找上下长边，再在表内统计横线、在评分区统计竖线。行列位置随扫描件变化。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EXPECTED_H_LINES = 11
EXPECTED_V_LINES = 15

SCORE_COL_START = 2
SCORE_COL_END = 12  # 不含小计
INDICATOR_ROWS = (4, 5, 6, 7, 8)


@dataclass
class Grid:
    h: list[int]  # 横线的 y 坐标，自上而下
    v: list[int]  # 竖线的 x 坐标，自左向右
    ok: bool
    note: str = ""
    header_row = 3
    data_rows = INDICATOR_ROWS
    score_column_count = SCORE_COL_END - SCORE_COL_START

    def row_band(self, r: int) -> tuple[int, int]:
        return self.h[r], self.h[r + 1]

    def col_band(self, c: int) -> tuple[int, int]:
        return self.v[c], self.v[c + 1]

    def score_col_band(self, index: int) -> tuple[int, int]:
        """第 index 个分值列（0 起，从左到右）的 x 区间。"""
        return self.col_band(SCORE_COL_START + index)


def _merge_runs(indices: np.ndarray, gap: int = 4) -> list[int]:
    """把相邻的线像素下标合并成线段中心。"""
    if indices.size == 0:
        return []
    centers: list[int] = []
    start = prev = int(indices[0])
    for raw in indices[1:]:
        i = int(raw)
        if i - prev <= gap:
            prev = i
            continue
        centers.append((start + prev) // 2)
        start = prev = i
    centers.append((start + prev) // 2)
    return centers


def _lines(density: np.ndarray, expected: int, thresholds: tuple[float, ...]) -> list[int]:
    """只算一次投影，逐级降低阈值兼容断线。"""
    best = []
    for threshold in thresholds:
        lines = _merge_runs(np.flatnonzero(density > threshold))
        if len(lines) == expected:
            return lines
        if abs(len(lines) - expected) < abs(len(best) - expected):
            best = lines
    return best


def find_grid(mask: np.ndarray) -> Grid:
    """只在上下边框之间找短横线，避免把表外的说明文字算作网格线。"""
    rows = mask.mean(axis=1)
    # 密集文字的黑像素总数也可能很高，边框还应当有连续的长线段。
    width = mask.shape[1]
    edges = [y for y in np.flatnonzero(rows > 0.35)
             if np.diff(np.flatnonzero(~mask[y]), prepend=-1, append=width).max() > width * 0.20]
    if len(edges) < 2:
        return Grid([], [], False, "没有找到表格上下边框")

    top, bottom = int(edges[0]), int(edges[-1])
    h = _lines(rows[top:bottom + 1], EXPECTED_H_LINES, (0.45, 0.35, 0.28, 0.22, 0.16))
    h = [top + y for y in h]
    # 第一行有独立的分隔线，评价等级也有合并格，所以只从下方完整的行取列坐标。
    start = h[INDICATOR_ROWS[0]] if len(h) == EXPECTED_H_LINES else top
    cols = mask[start:bottom + 1].mean(axis=0)
    v = _lines(cols, EXPECTED_V_LINES, (0.70, 0.55, 0.40, 0.30, 0.20))
    if len(h) == EXPECTED_H_LINES and len(v) == EXPECTED_V_LINES:
        return Grid(h, v, True)
    return Grid(h, v, False, f"网格线数量异常：横线 {len(h)}/11，竖线 {len(v)}/15")
