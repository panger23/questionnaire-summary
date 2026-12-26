"""核心逻辑的单元测试（不依赖真实问卷 PDF）。

跑法：.venv/bin/python -m unittest discover -s tests
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine.grid import Grid, _merge_runs, find_grid  # noqa: E402
from src.engine.header import Header, parse_header  # noqa: E402
from src.engine.pipeline import NotQuestionnaireError, process_pdf  # noqa: E402
from src.engine.marks import (  # noqa: E402
    AMBIGUOUS_SECOND_RATIO,
    CELL_INSET,
    INDICATOR_ROWS,
    SCORE_COL_END,
    SCORE_COL_START,
    read_indicator_rows,
    sum_scores,
    top_two,
)
from src.llm.client import parse_verdict  # noqa: E402
from src.llm.config import masked_key  # noqa: E402

# 一份合成网格：11 条横线、15 条竖线，尺寸和真实扫描件同一量级
H = [765, 945, 1020, 1096, 1285, 1390, 1495, 1600, 1705, 1810, 1914]
V = [202, 348, 1322, 1456, 1589, 1721, 1854, 1987, 2119, 2252,
     2385, 2518, 2651, 2784, 3278]


# 测试用表格是 10 档（10分…1分），显式给出布局，不依赖表头 OCR
LAYOUT = [(i, 10 - i) for i in range(10)]


def make_mask() -> np.ndarray:
    return np.zeros((2458, 3520), dtype=bool)


def paint_cell(mask: np.ndarray, row: int, score_col_index: int, thickness: int = 20) -> None:
    """在 (row, 第 score_col_index 个分值列) 里画一块墨。"""
    y0, y1 = H[row], H[row + 1]
    col = SCORE_COL_START + score_col_index
    x0, x1 = V[col], V[col + 1]
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    mask[cy - thickness:cy + thickness, cx - thickness:cx + thickness] = True


class GridTests(unittest.TestCase):
    def test_merge_runs(self):
        self.assertEqual(_merge_runs(np.array([5, 6, 7, 20, 21])), [6, 20])
        self.assertEqual(_merge_runs(np.array([], dtype=int)), [])

    def test_ignore_instructions_and_follow_actual_borders(self):
        mask = make_mask()
        mask[600:605, ::2] = True  # 说明文字的墨量超过分值表头的短横线
        mask[2100:2105, ::2] = True
        h, v = H.copy(), V.copy()
        h[1] += 25
        v[2] += 50
        for row, y in enumerate(h):
            left, right = (v[2], v[12]) if row in (2, 3) else (v[0], v[-1])
            mask[y, left:right + 1] = True
        for x in v:
            mask[h[4]:h[-1] + 1, x] = True
        grid = find_grid(mask)
        self.assertTrue(grid.ok)
        self.assertEqual((grid.h, grid.v), (h, v))
        self.assertEqual(grid.score_column_count, 10)
        self.assertEqual(grid.score_col_band(9), (v[11], v[12]))

    def test_header_uses_one_ocr_even_with_wide_padding(self):
        crop = np.full((100, 800), 255, dtype=np.uint8)
        crop[:, 30:731:100] = 0
        with patch("src.engine.header._ocr_selected_cells",
                   return_value=["某分行专项审计", "张三", "李四"]) as read, \
             patch("src.engine.header._ocr") as fallback:
            self.assertEqual(parse_header(crop), Header("某分行专项审计", "张三", "李四"))
        read.assert_called_once()
        self.assertEqual(read.call_args.args[2], [1, 3, 5])
        fallback.assert_not_called()


class MarkTests(unittest.TestCase):
    def test_single_mark_is_read(self):
        mask = make_mask()
        for row in INDICATOR_ROWS:
            paint_cell(mask, row, 0)  # 全部勾在 10 分
        grid = Grid(h=H, v=V, ok=True)
        readings = read_indicator_rows(mask, grid, LAYOUT)
        self.assertEqual([r.score for r in readings], [10] * 5)
        self.assertEqual(sum_scores(readings), 50)
        self.assertFalse(any(r.note for r in readings))

    def test_mark_in_middle_column(self):
        mask = make_mask()
        for row in INDICATOR_ROWS:
            paint_cell(mask, row, 2)  # 8 分
        grid = Grid(h=H, v=V, ok=True)
        self.assertEqual([r.score for r in read_indicator_rows(mask, grid, LAYOUT)], [8] * 5)

    def test_two_marks_is_flagged(self):
        mask = make_mask()
        for row in INDICATOR_ROWS:
            paint_cell(mask, row, 0)
        paint_cell(mask, INDICATOR_ROWS[0], 3, thickness=18)  # 再多画一个 7 分
        grid = Grid(h=H, v=V, ok=True)
        readings = read_indicator_rows(mask, grid, LAYOUT)
        self.assertTrue(readings[0].note, "两个格子都有墨时必须给出提示")
        best, second, _, _ = top_two(readings[0].ratios)
        self.assertGreater(second / best, AMBIGUOUS_SECOND_RATIO)

    def test_empty_row_gives_none(self):
        mask = make_mask()
        for row in INDICATOR_ROWS[1:]:
            paint_cell(mask, row, 0)
        grid = Grid(h=H, v=V, ok=True)
        readings = read_indicator_rows(mask, grid, LAYOUT)
        self.assertIsNone(readings[0].score)
        self.assertIsNone(sum_scores(readings))

    def test_heaviest_column_wins_even_with_vertical_stroke(self):
        mask = make_mask()
        for row in INDICATOR_ROWS:
            paint_cell(mask, row, 0, thickness=8)
        mask[H[4]:H[9], V[3]+30:V[3]+60] = True
        readings = read_indicator_rows(mask, Grid(H, V, True))
        self.assertEqual([r.score for r in readings], [9] * 5)
        self.assertTrue(all(r.note for r in readings))


class PipelineTests(unittest.TestCase):
    def test_local_and_optional_review(self):
        from src.llm.client import RowVerdict

        mask = make_mask()
        for y in H:
            mask[y:y + 4, V[0]:V[-1]] = True
        for x in V:
            mask[H[4]:H[-1], x:x + 4] = True
        for row in INDICATOR_ROWS:
            paint_cell(mask, row, 0)
        clean = np.where(mask, 0, 255).astype(np.uint8)
        paint_cell(mask, 4, 1, thickness=15)
        flagged = np.where(mask, 0, 255).astype(np.uint8)
        for mode, calls in (("local", 0), ("flagged", 5), ("all", 10)):
            client = Mock()
            client.usage.failures = 0
            client.read_row.return_value = RowVerdict(10, 1)
            pages = [(1, clean), (2, flagged)]
            with patch("src.engine.pipeline.count_pages", return_value=2), \
                 patch("src.engine.pipeline.render_pages", return_value=pages), \
                 patch("src.engine.pipeline.parse_header", return_value=Header("某分行专项审计", "张三", "李四")) as read:
                out = process_pdf("test.pdf", llm_client=None if mode == "local" else client,
                                  llm_scope=mode)
            self.assertEqual(read.call_count, 2)
            self.assertEqual([r.total for r in out.results], [50, 50])
            self.assertEqual(client.read_row.call_count, calls)
            if calls:
                self.assertEqual(client.read_row.call_args.args[1], [str(i) for i in range(10, 0, -1)])

    def test_blank_file_rejected(self):
        blank = np.full((100, 100), 255, dtype=np.uint8)
        with patch("src.engine.pipeline.count_pages", return_value=1), \
             patch("src.engine.pipeline.render_pages", return_value=[(1, blank)]), \
             self.assertRaises(NotQuestionnaireError):
            process_pdf("blank.pdf")


class LlmParseTests(unittest.TestCase):
    def test_parse(self):
        verdict = parse_verdict('```json\n{"score": 7, "marks": 2}\n```')
        self.assertEqual(verdict.score, 7)
        self.assertEqual(verdict.marks, 2)

    def test_parse_without_marks(self):
        self.assertEqual(parse_verdict('{"score": 10}').marks, 1)

    def test_parse_null_score(self):
        verdict = parse_verdict('{"score": null, "marks": 0}')
        self.assertIsNone(verdict.score)
        self.assertEqual(verdict.marks, 0)

    def test_parse_garbage(self):
        self.assertIsNone(parse_verdict("模型不知道"))
        self.assertIsNone(parse_verdict('{"score": 11, "marks": 1}'))

    def test_masked_key(self):
        self.assertEqual(masked_key("sk-1234567890abcd"), "sk-****abcd")
        self.assertEqual(masked_key(""), "")


class WebSerializationTests(unittest.TestCase):
    """手工改分 / 采用 LLM 之后，标记列表里必须都是 Flag 对象，序列化不能崩。

    之前这里踩过坑：往 r.flags 里塞纯字符串，编辑分数后整个接口 500。
    """

    @staticmethod
    def _make_row():
        from src.engine.header import Header
        from src.engine.marks import RowReading
        from src.engine.pipeline import Flag, PageResult

        readings = [
            RowReading(row=row, score=10, ratios=[0.04] + [0.0] * 9)
            for row in (4, 5, 6, 7, 8)
        ]
        return PageResult(
            page=3,
            header=Header("2025年日照分行常规审计", "陈霄", "綦光磊"),
            readings=readings,
            total=50,
            grid_ok=True,
            flags=[Flag("短句说明", "技术细节")],
        )

    def test_row_serializes(self):
        from src.web.app import _row

        data = _row(self._make_row())
        self.assertEqual(data["flags"][0]["short"], "短句说明")
        self.assertEqual(data["flags"][0]["detail"], "技术细节")

    def test_add_flag_keeps_flag_objects(self):
        from src.web.app import _add_flag, _row

        r = self._make_row()
        _add_flag(r, "这一行手动改过分数")
        data = _row(r)  # 以前这步会 AttributeError
        self.assertEqual(data["flags"][-1]["short"], "这一行手动改过分数")
        _add_flag(r, "这一行手动改过分数")  # 重复添加不叠加
        self.assertEqual(len(r.flags), 2)


class JobStoreTests(unittest.TestCase):
    """内存里的任务必须按数量淘汰，否则长期使用内存只涨不降。"""

    def test_evicts_finished_jobs_only(self):
        from src.web.jobs import JobStore

        store = JobStore()
        store.MAX_JOBS = 2
        a = store.create("a.pdf", b"%PDF-1", False)
        a.status = "done"
        b = store.create("b.pdf", b"%PDF-2", False)
        b.status = "error"
        c = store.create("c.pdf", b"%PDF-3", False)
        c.status = "running"
        d = store.create("d.pdf", b"%PDF-4", False)  # queued

        self.assertIsNone(store.get(a.id))       # 最老的已完成任务被淘汰
        self.assertIsNone(store.get(b.id))
        self.assertIsNotNone(store.get(c.id))    # 跑着的不能丢
        self.assertIsNotNone(store.get(d.id))

    def test_never_evicts_running(self):
        from src.web.jobs import JobStore

        store = JobStore()
        store.MAX_JOBS = 1
        running = [store.create(f"r{i}.pdf", b"%PDF", False) for i in range(3)]
        for job in running:
            job.status = "running"
        self.assertTrue(all(store.get(job.id) is not None for job in running))


class AnnotateTests(unittest.TestCase):
    """给模型的行图标签必须跟随表格实际档位，不能写死 10..1。"""

    def test_custom_labels(self):
        from src.llm.prep import BAND_HEIGHT, annotate_row

        img = np.full((60, 500, 3), 255, dtype=np.uint8)
        out = annotate_row(img, ["5", "4", "3", "2", "1"])
        self.assertEqual(out.shape[0], 60 + BAND_HEIGHT)
        self.assertEqual(out.shape[1], 500)

    def test_default_labels(self):
        from src.llm.prep import annotate_row

        img = np.full((60, 500, 3), 255, dtype=np.uint8)
        self.assertEqual(annotate_row(img).shape[0], 60 + 46)


class LayoutConstantTests(unittest.TestCase):
    def test_geometry_expectations(self):
        self.assertEqual(len(H), 11)
        self.assertEqual(len(V), 15)
        self.assertEqual(len(INDICATOR_ROWS), 5)
        self.assertEqual(SCORE_COL_END - SCORE_COL_START, 10)
        self.assertLess(CELL_INSET, (H[1] - H[0]) / 4)


if __name__ == "__main__":
    unittest.main()
