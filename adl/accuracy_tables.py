"""Accuracy on the test questions, one small table per experiment, as an Excel workbook for reading.

    python -m adl.results_table      # first: writes results/tables/cells.csv and text_and_shared.csv
    python -m adl.accuracy_tables    # then: writes results/tables/ADL_正確率表.xlsx

Needs openpyxl, no GPU. Rows are questions, two per question: the target neurons off, and as many random
neurons off (mean of 3 masks). Columns are the conditions. A cell is the accuracy in % and, in brackets,
the change from the intact model in points, so negative = worse (the opposite sign of G in results_table).

Only citable test-set results are used. To add a condition, add a column to TABLES.
"""
import csv
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

LIMIT = 5  # points, as in adl.test_report
OUT = Path(__file__).resolve().parent.parent / "results/tables"
BOOK = OUT / "ADL_正確率表.xlsx"

NINE = ["場景", "看臉情緒", "聽聲情緒", "物體", "看臉性別", "聽聲性別", "聽句子", "看臉年齡", "聽聲年齡"]
RAV = ["看臉情緒", "聽聲情緒", "影音情緒", "看臉性別", "聽聲性別", "聽句子", "看臉強度", "聽聲強度"]
OMNI = ["", "：AV Event Alignment", "：Comparative", "：Context understanding", "：Event Sequence", "：Inference",
        "：Reasoning"]
TEXT = ["英文情緒句（MELD）", "中文情緒句（CPED）", "文字分類（TREC）"]
FIVE = [f"五選一（沒有中性） {k}" for k in ("看臉", "聽聲", "英文", "中文")]
PAIR = [f"情緒配對 {k}" for k in ("看臉", "聽聲", "英文", "中文")]
OTHER = [f"非情緒配對 {k}" for k in ("看臉", "聽聲", "同一句", "文字同類")]
SHOW = {"聽句子": "聽聲句子", "影音情緒": "臉和聲音一起給", "看臉強度": "看臉強度（情緒多強烈）", "聽聲強度": "聽聲強度（情緒多強烈）",
        "Daily-Omni": "全部題目", "Daily-Omni：AV Event Alignment": "影音事件對齊（AV Event Alignment）",
        "Daily-Omni：Comparative": "比較（Comparative）", "Daily-Omni：Context understanding": "情境理解（Context understanding）",
        "Daily-Omni：Event Sequence": "事件順序（Event Sequence）", "Daily-Omni：Inference": "推論（Inference）",
        "Daily-Omni：Reasoning": "推理（Reasoning）",
        **{q: q.replace("（沒有中性） ", "：") for q in FIVE}, **{q: q.replace(" ", "：") for q in PAIR},
        **dict(zip(OTHER, ("非情緒配對：看臉認同一人", "非情緒配對：聽聲認同一人", "非情緒配對：聽聲找同一句",
                           "非情緒配對：文字找同類問題")))}
DESCRIBED = {"影音情緒", "看臉強度", "聽聲強度"}  # no pass criterion (T20c, T21): neither bold nor starred

A, B, C = "A_media_spec", "B_media_excl", "C_media_excl2"
MEDIA, ALL, VIDEO = "媒體 token", "所有位置", "只關影片 token"
SIZES = ["0.01", "0.1", "0.25", "0.5", "1", "2", "5", "10", "20", "50"]


def main_run(mask, size):
    """The experiment that holds the citable run of a final mask at this size, media tokens only."""
    return {(A, "5"): "T15", (B, "5"): "T16", (C, "1"): "T18", (C, "5"): "T18"}.get((mask, size), "T27d")


def final(mask, size):
    return [(main_run(mask, size), mask, size, MEDIA)]


def sizes(letter, mask, own, found):
    return (f"6{letter.lower()}", f"關{letter}多少", f"關 {letter}，從 0.01% 到 50%（想影響：{own}）", NINE,
            [(f"{s}%", final(mask, s)) for s in SIZES],
            [found, {"A": "5% 取自 T15", "B": "5% 取自 T16", "C": "1% 和 5% 取自 T18"}[letter]
             + "，0.01% 和 50% 取自 rayhuang 的補跑，其他大小取自劉正皓的 L40 結果（T27d）。"])


CHOICE = "這張表只比選項的分數，取最高的當答案，和前面讓模型直接作答的正確率算法不同，不能直接互比。"
C_NOTE = "C 預先指定的主要結果是 5%，沒有通過（聽聲年齡也掉）。這裡用的是次要結果 1%，5% 見表 6c。"
B1_NOTE = "B 預先指定的是 5%（T16）。論文的主結果改用 B 1%，是看過大小掃描（T27d）之後才選的。"

# id, sheet name, title, questions, [(column, [(experiment, mask, size, where), ...])], notes.
# A column with several sources takes each question from the first source that has it.
TABLES = [
    ("1", "主要結果", "主要結果：關掉最終版的 A、B、C", NINE,
     [("關 A（5%）", final(A, "5")), ("關 B（5%）", final(B, "5")), ("關 B（1%）", final(B, "1")),
      ("關 C（1%）", final(C, "1"))],
     ["A 想影響場景，B 想影響看臉情緒，C 想影響聽聲情緒。", B1_NOTE, C_NOTE]),
    ("2", "B和C一起關", "B 和 C 一起關，和各自關比較", NINE[:3] + ["影音情緒"] + NINE[3:],
     [("關 B（5%）", final(B, "5") + [("T21", B, "5", MEDIA)]), ("關 B（1%）", final(B, "1") + [("T21", B, "1", MEDIA)]),
      ("關 B（1%），影音題只關影片", [("T29", B, "1", VIDEO)]),
      ("關 C（1%）", final(C, "1") + [("T21", C, "1", MEDIA)]),
      ("同時關 B＋C", [("T20a", "BC_media", "5+1", MEDIA), ("T21", "BC_media", "5+1", MEDIA)])],
     ["「臉和聲音一起給」是同一段影片同時給影像和聲音（T21），只描述，不標粗體和＊。",
      "「影音題只關影片」是 T29：只在影片的位置關 B，聲音那段完整。", B1_NOTE]),
    ("3", "換新題目", "換一批沒用過的題目", NINE,
     [("關 C（1%）", [("T19", C, "1", MEDIA)]), ("關新版 B（2%，所有位置都關）", [("T28", "B_all_excl", "2", ALL)])],
     ["新版 B（T28）在前文、媒體、題目三段各自排除聲音神經元，是看過 T27a 的結果才設計的。"]),
    ("4", "換新演員", "換成 RAVDESS 的 24 位新演員", RAV,
     [("關 B（5%）", [("T20b", B, "5", MEDIA)]), ("關 B（1%）", [("T20b", B, "1", MEDIA)]),
      ("關 B（1%），影音題只關影片", [("T29 RAVDESS", B, "1", VIDEO)]),
      ("關 C（1%）", [("T20b", C, "1", MEDIA)]), ("同時關 B＋C", [("T20b", "BC_media", "5+1", MEDIA)])],
     ["「臉和聲音一起給」和兩個強度題只描述，不標粗體和＊。",
      "「影音題只關影片」是 T29 在 RAVDESS 上的重複：只在影片的位置關 B，聲音那段完整。", B1_NOTE]),
    ("5", "整體能力", "整體能力：Daily-Omni 四選一", [f"Daily-Omni{k}" for k in OMNI],
     [("關 A（5%）", [("T27c", A, "5", MEDIA)]), ("關 B（5%）", [("T27c", B, "5", MEDIA)]),
      ("關 B（1%）", [("T27c", B, "1", MEDIA)]), ("關 C（1%）", [("T27c", C, "1", MEDIA)])],
     ["用來檢查模型有沒有整體變笨，沒有想影響的題目，所以沒有粗體。影片和聲音的位置都關。"]),
    sizes("A", A, "場景", "5% 到 20% 符合通過標準。50% 的＊是隨機關掉得比較多，不是關 A 傷到聽聲性別。"),
    sizes("B", B, "看臉情緒", "0.1% 到 50% 都符合通過標準。10% 以上看臉年齡也低了 7 到 9 點，但 95% 區間含 0，所以沒有標＊。"),
    sizes("C", C, "聽聲情緒", "0.25% 到 2% 符合通過標準。5% 起連帶傷到聽聲年齡或聽聲性別。"),
    ("7", "關哪些位置", "只在影音輸入的位置關，和整段輸入都關比較", NINE,
     [(f"{k}（{s}%）{w}", src) for k, m, s in (("A", A, "5"), ("B", B, "5"), ("C", C, "1"))
      for w, src in (("只關影音輸入", final(m, s)), ("所有位置都關", [("T27a", m, s, ALL)]))],
     ["所有位置都關時，A 符合通過標準，B 和 C 不符合。",
      "B 的兩個＊方向相反：聽聲情緒變好，聽聲年齡變差。C 的＊是隨機關掉得比較多，不是關 C 傷到聽聲性別。"]),
    ("8", "排除門檻", "挑神經元時的排除門檻：5%、10%、20%", NINE,
     [(f"{k}（關 {s}%）門檻 {t}%", final(m, s) if t == "10" else [("T27b", f"{m}_top{t}", s, MEDIA)])
      for k, m, s in (("B", B, "5"), ("C", C, "1"), ("C", C, "5")) for t in ("5", "10", "20")],
     ["門檻 10% 就是最終版。門檻越高，排除掉越多對別的題目重要的神經元。",
      "C 關 5%、門檻 5% 沒有＊，是因為聽聲年齡的 95% 區間太寬，不能當成沒有傷到的證據。"]),
    ("9a", "A的挑法", "A 的挑法演進（想影響：場景）", NINE,
     [("活化差異 5%", [("T8", "A", "5", ALL)]), ("場景歸因 1%", [("T12", "A_attr", "1", ALL)]),
      ("場景歸因 5%", [("T12", "A_attr", "5", ALL)]),
      ("場景減物體 1%", [("T13", "A_spec", "1", ALL), ("T12", "A_spec", "1", ALL)]),
      ("場景減物體 5%", [("T12", "A_spec", "5", ALL)]), ("只看圖片的場景歸因 5%", [("T15", "A_media", "5", MEDIA)]),
      ("最終版 5%", final(A, "5"))],
     ["最後兩欄只在影音輸入的位置關，其他欄所有位置都關。",
      "「場景減物體 1%」的兩個情緒題取自 T12，其他七題取自 T13，和 T13 的判定用同一組數字。"]),
    ("9b", "B的挑法", "B 的挑法演進（想影響：看臉情緒）", NINE,
     [("活化差異 0.1%", [("T8", "B", "0.1", ALL)]), ("活化差異 5%", [("T8", "B", "5", ALL)]),
      ("活化差異 5%，只平均影片位置", [("T10", "B_modal", "5", ALL)]),
      ("活化差異 5%，扣掉片長影響", [("T10", "B_resid", "5", ALL)]), ("看臉歸因 1%", [("T11", "B_attr", "1", ALL)]),
      ("看臉歸因 5%", [("T11", "B_attr", "5", ALL)]), ("最終版 5%", final(B, "5"))],
     ["最後一欄只在影音輸入的位置關，其他欄所有位置都關。", "控制片長的兩欄（T10）在測試集只測了聽聲情緒。"]),
    ("9c", "C的挑法", "C 的挑法演進（想影響：聽聲情緒）", NINE,
     [("活化差異 5%", [("T8", "C", "5", ALL)]), ("聽聲歸因，只排除看臉 1%", [("T17", "C_media_excl", "1", MEDIA)]),
      ("最終版 1%", final(C, "1"))],
     ["第一欄所有位置都關，後兩欄只在影音輸入的位置關。", C_NOTE]),
    ("10", "文字情緒", "關掉 B、C 後還懂不懂文字情緒", TEXT,
     [(f"關 {k}（{s}%）{w}", [("T23", k, "", p)]) for k, s in (("B", "5"), ("C", "1"))
      for w, p in (("只關引句", "只關引句"), ("整段都關", "整段"))],
     [CHOICE, "B、C 本來就不是要影響文字題，所以沒有粗體。"]),
    ("11", "共用神經元", "臉、聲音、文字共用的情緒神經元：候選 D、D1、E", NINE + TEXT,
     [("關 D（530 個）", [("T24", "D", "", "刺激之後")]), ("關 D1（5,304 個）", [("T24", "D1", "", "刺激之後")]),
      ("關 E（530 個）", [("T25", "E", "", "刺激之後")])],
     [CHOICE, "在影片、聲音或句子之後的位置關。三組都是探索性結果，沒有達到事先訂的門檻。"]),
    ("12", "是不是情緒判斷", "E 影響的是情緒判斷，還是別的東西", FIVE + PAIR + OTHER,
     [("關 E", [("T26", "E", "", "刺激之後")]), ("關 D1", [("T26", "D1", "", "刺激之後")]),
      ("關 B（5%）", [("T26", "B", "", "媒體或引句")]), ("關 C（1%）", [("T26", "C", "", "媒體或引句")]),
      ("關 E，參考之後全關", [("T26", "E_ar", "", "參考之後")])],
     [CHOICE, "五選一：情緒題拿掉中性選項。情緒配對：兩個選項裡，哪個和參考的情緒相同。非情緒配對是對照題。",
      "E 和 D1 在題目素材之後的位置關，B 和 C 在素材本身的位置關。最後一欄只有配對題有測。",
      "四個情緒配對和兩個「認同一人」，原模型都不到 60%（50% 等於亂猜），依事先訂的規則無法判讀。結論是 E 沒有通過。"]),
]
OWN = {"A": {"場景"}, "B": {"看臉情緒", FIVE[0], PAIR[0]}, "C": {"聽聲情緒", FIVE[1], PAIR[1]},
       "D": {"看臉情緒", "聽聲情緒", *TEXT[:2], *FIVE, *PAIR}}
OWN |= {"BC": OWN["B"] | OWN["C"], "E": OWN["D"]}


def exact(percent, count):
    """The accuracy as an exact fraction, undoing the four decimals of the CSV, so a change is rounded only once."""
    hits = round(percent * count / 100)
    assert abs(100 * hits / count - percent) < 0.006, (percent, count)
    return Fraction(100 * hits, count)


def one(x):
    return (Decimal(x.numerator) / x.denominator).quantize(Decimal("0.1"), ROUND_HALF_UP)


def change(x):
    d = one(x)
    return "0.0" if d == 0 else ("+" if d > 0 else "−") + str(abs(d))


def rows(name):
    with open(OUT / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load():
    """{(experiment, mask, size, where, question): result} of every citable test-set cell."""
    out = {}

    def put(key, n, base, target, random, worse, lo, hi):
        assert key not in out, key
        out[key] = {"n": n, "base": exact(base, n), "target": exact(target, n), "random": exact(random, 3 * n),
                    "far": abs(worse) > LIMIT and not lo <= 0 <= hi}

    for r in rows("cells.csv"):
        if r["可引用"] == "是" and r["切分"] != "驗證集" and r["隨機平均正確率"]:
            assert r["隨機各組正確率"].count("/") == 2, r
            exp = r["實驗"]
            if exp == "T20":  # two question banks with the same task names
                exp += "b" if r["題庫"] == "RAVDESS" else "a"
            elif exp == "T29" and r["題庫"] == "RAVDESS":
                exp += " RAVDESS"
            put((exp, r["遮罩"], r["大小 %"].removesuffix(".0"), r["歸零位置"], r["任務"]), int(r["題數"]),
                *(100 * float(r[k]) for k in ("原模型正確率", "目標正確率", "隨機平均正確率")),
                *(float(r[k]) for k in ("G", "G 下界", "G 上界")))
    for r in rows("text_and_shared.csv"):
        if r["指標"] == "正確率" and r["實驗"] != "T22":  # T22 rescored the runs of T16-T21
            put((r["實驗"], r["遮罩"], "", r["歸零位置"], r["題目"]), int(r["題數"]),
                *(float(r[k]) for k in ("原模型", "目標", "隨機平均", "目標 − 隨機", "下界", "上界")))
    return out


def fill(table, results, used):
    """[(question, intact, [(target text, random text, own?) or None, ...]), ...] and the notes the data calls for."""
    _, _, _, questions, columns, _ = table
    body, count, moved = [], [], {}
    for q in questions:
        cells = []
        for name, sources in columns:
            key = next((k for s in sources if (k := (*s, q)) in results), None)
            if key:
                used.add(key)
            cells.append(results.get(key))
        first = next(c for c in cells if c)
        line = []
        for (name, sources), c in zip(columns, cells):
            if c is None:
                line.append(None)
                continue
            assert c["n"] == first["n"], (q, name)
            if c["base"] != first["base"]:
                moved.setdefault(name.split("（")[0], []).append(f"{SHOW.get(q, q)} {one(c['base'])}")
            mask = sources[0][1]
            own = q in OWN["BC" if mask.startswith("BC") else mask[0]] and q not in DESCRIBED
            star = "＊" if c["far"] and not own and q not in DESCRIBED else ""
            line.append((f"{one(c['target'])}（{change(c['target'] - c['base'])}）{star}",
                         f"{one(c['random'])}（{change(c['random'] - c['base'])}）", own))
        body.append((SHOW.get(q, q), float(one(first["base"])), line))
        count.append(f"{SHOW.get(q, q).split('（')[0] if q in SHOW else q} {first['n']}")
    notes = ["題數：" + "、".join(count) + "。"]
    notes += [f"「{name}」是另一批跑的，原模型略有不同：{'、'.join(v)}。括號內的差是和這一批的原模型相比。"
              for name, v in moved.items()]
    return body, notes


GUIDE = [
    "每張表的格式都一樣：橫列是題目，直欄是關掉的條件，格子是正確率（%）。",
    "題目來源：表 4 是 RAVDESS，表 5 是 Daily-Omni，表 10 和 11 的文字題是 MELD、CPED、TREC，表 12 的臉和聲音是 RAVDESS。"
    "其他都是 CREMA-D、Places365、Caltech-101 的測試集。",
    "括號內是和原模型的差，單位是百分點，負的代表變差。先用答對題數算完才進位，所以和表面數字相減可能差 0.1。",
    "每題有兩列。第一列關掉挑出來的神經元，第二列「隨機關」是隨機關掉同一層、同樣多的神經元，取 3 組平均。",
    "粗體：這組神經元原本想影響的題目。",
    "＊：不是想影響的題目，但和隨機關相差超過 5 點，而且 95% 區間不含 0。兩個方向都算，也可能是隨機關掉得比較多。",
    "沒測：這個條件沒有跑這一題。",
    "通過標準：想影響的題目比隨機關多掉 5 點以上（95% 區間不含 0），其他題都沒有＊。",
    "影音輸入的位置：圖片、影片、聲音的 token。百分比是關掉的神經元占全部 530,432 個的比例。",
    "區間、AUROC、驗證集結果和檢查用的重跑不在這裡，請查同資料夾的 ADL_實驗總表.xlsx。那份的 G 是正值代表變差，和這裡相反。",
    "不要直接改這個檔案，重跑 python -m adl.accuracy_tables 會蓋掉。",
]


def save(filled, results):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.properties import PageSetupProperties
    head, band = PatternFill("solid", fgColor="1F3864"), PatternFill("solid", fgColor="F2F2F2")
    line, white = Side(style="thin", color="A6A6A6"), Font(bold=True, color="FFFFFF")
    middle, left = (Alignment(horizontal=h, vertical="center", wrap_text=True) for h in ("center", "left"))
    link = Font(color="0563C1", underline="single")

    def width(text):
        return sum(2 if ord(x) > 255 else 1 for x in text)

    def header(ws, row, names):
        for j, name in enumerate(names, 1):
            x = ws.cell(row, j, name)
            x.fill, x.font, x.alignment = head, white, middle

    def paragraph(ws, row, text, last, total):
        """One wrapped line across the table; Excel does not size merged rows, so the height is set here."""
        ws.merge_cells(start_row=row, end_row=row, start_column=1, end_column=last)
        ws.cell(row, 1, text).alignment = Alignment(vertical="top", wrap_text=True)
        ws.row_dimensions[row].height = 17 * -(-width(text) // int(0.88 * total))

    wb = Workbook()
    index = wb.active
    index.title = "目錄"
    index["A1"] = "ADL 正確率表"
    index["A1"].font = Font(bold=True, size=14)
    header(index, 3, ["表", "內容", "直欄", "實驗編號"])
    for j, w in enumerate((6, 50, 70, 22), 1):
        index.column_dimensions[get_column_letter(j)].width = w
    for i, (table, body, extra) in enumerate(filled, 4):
        tid, sheet, title, questions, columns, notes = table
        name = f"{tid} {sheet}"
        exps = sorted({s[0] for _, sources in columns for s in sources if any((*s, q) in results for q in questions)},
                      key=lambda e: (int("".join(filter(str.isdigit, e))), e))
        heads = "｜".join(c for c, _ in columns)
        for j, v in enumerate((tid, title, "原模型｜" + heads, "、".join(exps)), 1):
            index.cell(i, j, v).alignment = middle if j == 1 else left
            index.cell(i, j).border = Border(bottom=line)
        index.cell(i, 2).hyperlink, index.cell(i, 2).font = f"#'{name}'!A1", link
        index.row_dimensions[i].height = 17 * -(-width("原模型｜" + heads) // 58)

        ws = wb.create_sheet(name)
        last = 3 + len(columns)
        widths = [max([12] + [width(q) + 5 for q, _, _ in body]), 16, 9] + [17 if len(columns) > 4 else 21] * len(columns)
        for j, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        ws["A1"] = f"表 {tid}　{title}"
        ws["A1"].font = Font(bold=True, size=14)
        paragraph(ws, 2, "正確率（%），括號內是和原模型的差（百分點，負的代表變差）。"
                  "粗體：想影響的題目。＊：不想影響卻和隨機關差超過 5 點的題目。", last, sum(widths))
        header(ws, 3, ["題目", "條件", "原模型"] + [c for c, _ in columns])
        ws.row_dimensions[3].height = 17 * max(-(-width(c) // 14) for c, _ in columns) + 6
        target = f"關 {tid[1].upper()}" if tid[0] == "6" else "關目標神經元"
        for k, (q, intact, cells) in enumerate(body):
            r = 4 + 2 * k
            for j, v in ((1, q), (3, intact)):
                ws.merge_cells(start_row=r, end_row=r + 1, start_column=j, end_column=j)
                ws.cell(r, j, v).alignment = left if j == 1 else middle
            ws.cell(r, 3).number_format = "0.0"
            ws.cell(r, 2, target).alignment = ws.cell(r + 1, 2, "隨機關").alignment = left
            for j, c in enumerate(cells, 4):
                for d, text in enumerate(c[:2] if c else ("沒測", "沒測")):
                    x = ws.cell(r + d, j, text)
                    x.alignment = middle
                    x.font = Font(bold=bool(c and c[2] and d == 0), color="000000" if c else "A6A6A6")
            ws.row_dimensions[r].height = ws.row_dimensions[r + 1].height = 18
            for j in range(1, last + 1):
                ws.cell(r + 1, j).border = Border(bottom=line)
                if j not in (1, 3):
                    ws.cell(r + 1, j).fill = band
        r = 5 + 2 * len(body)
        for text in notes + extra:
            paragraph(ws, r, text, last, sum(widths))
            r += 1
        x = ws.cell(r, 1, "回目錄")
        x.hyperlink, x.font = "#'目錄'!A1", link
        ws.freeze_panes = "D4"
    r = 5 + len(filled)
    index.cell(r, 1, "怎麼看").font = Font(bold=True)
    for k, text in enumerate(GUIDE, r + 1):
        paragraph(index, k, text, 4, 148)
    index.freeze_panes = "A4"
    for ws in wb:  # one printed page per table
        ws.page_setup.orientation, ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = "landscape", 1, 1
        ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    wb.save(BOOK)


def main():
    results, used, filled = load(), set(), []
    for table in TABLES:
        filled.append((table, *fill(table, results, used)))
    save(filled, results)
    print(f"{len(filled)} tables, {sum(c is not None for _, body, _ in filled for _, _, cs in body for c in cs)} cells")
    left = sorted({k[:4] for k in results} - {k[:4] for k in used})
    print("citable test conditions in no table:", left or "none")


if __name__ == "__main__":
    main()
