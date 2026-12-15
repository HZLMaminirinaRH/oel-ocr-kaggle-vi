#!/usr/bin/env python3
"""Générateur déterministe du corpus vietnamien isolé data_v3 (1800 train / 10 val / 10 test)."""
from collections import Counter
from pathlib import Path
import random
import shutil
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def main():
    base = Path.home() / "oel-ocr-parity/kaggle_vi"
    src_dir = base / "data/lines_vi"
    out_dir = base / "data_v3/lines_vi"
    if out_dir.exists():
        raise FileExistsError(f"Sortie déjà existante, refus d’écraser: {out_dir}")

    font_dir = Path("/data/data/com.termux/files/usr/share/fonts/TTF")
    main_font = font_dir / "DejaVuSans.ttf"
    alt_fonts = [
        p for p in (
            main_font,
            font_dir / "DejaVuSansCondensed.ttf",
            font_dir / "DejaVuSerif.ttf",
        ) if p.is_file()
    ]
    assert main_font.is_file(), f"Police introuvable: {main_font}"

    def read_tsv(p):
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rel, txt = line.split("\t", 1)
                rows.append((rel, unicodedata.normalize("NFC", txt)))
        return rows

    orig_train = read_tsv(src_dir / "train.tsv")
    val_rows = read_tsv(src_dir / "val.tsv")
    test_rows = read_tsv(src_dir / "test.tsv")
    forbidden = {t for _, t in (val_rows + test_rows)}

    (out_dir / "train").mkdir(parents=True)
    shutil.copytree(src_dir / "val", out_dir / "val")
    shutil.copytree(src_dir / "test", out_dir / "test")
    (out_dir / "val.tsv").write_text(
        "\n".join(f"data/lines_vi/val/{Path(r).name}\t{t}" for r, t in val_rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "test.tsv").write_text(
        "\n".join(f"data/lines_vi/test/{Path(r).name}\t{t}" for r, t in test_rows) + "\n",
        encoding="utf-8",
    )

    train_lines = []
    for idx, (rel, txt) in enumerate(orig_train, 1):
        src_img = src_dir / "train" / Path(rel).name
        dst_name = f"{idx:04d}.png"
        shutil.copy2(src_img, out_dir / "train" / dst_name)
        train_lines.append((f"data/lines_vi/train/{dst_name}", txt))

    subjects = [
        "Quán nhỏ", "Bưu cục B", "Tài xế G", "Sinh viên K", "Kỹ sư L",
        "Hành khách Q", "Nhân viên S", "Cô giáo", "Bác sĩ", "Người quản lý",
        "Đoàn tàu", "Cửa hàng", "Nhà ga chính", "Thư viện", "Phòng vé",
    ]
    actions = [
        "mở cửa lúc", "đóng cửa đúng", "khởi hành từ", "kiểm tra kỹ",
        "ghi nhận tại", "gửi thông báo ở", "chuẩn bị hồ sơ cho",
        "hướng dẫn khách tại", "sắp xếp tài liệu ở", "rà soát cẩn thận",
    ]
    places = [
        "sân ga B", "đường ray số", "cổng K", "khu vực Q", "quầy S",
        "bến xe G", "tầng hai", "phòng lưu trữ", "bên sông", "trung tâm",
    ]
    tails = [
        "sáng nay!", "buổi tối.", "rất cẩn thận.", "theo đúng lịch!",
        "trong giờ làm việc.", "với giá", "nặng khoảng", "từ lúc",
    ]
    diacritic_phrases = [
        "Mỗi giỏ quả nhỏ đều có nhãn ghi rõ trọng lượng!",
        "Kỹ thuật viên sửa chữa thiết bị ở xưởng gỗ cũ.",
        "Bữa trưa hôm nay có bún chả, phở bò và sữa đậu nành!",
        "Những quyển vở mới được xếp ngay ngắn trên kệ gỗ.",
        "Đừng quên giữ lại biên lai thanh toán khi rời quầy!",
        "Chiếc đồng hồ cũ vẫn chạy chính xác từng giây một.",
        "Trời đổ mưa rào nhưng đường phố vẫn sáng rực ánh đèn.",
        "Hãy kiểm tra kỹ chữ ký, ngày tháng và mã số hồ sơ!",
        "Quán cà phê góc phố phục vụ từ sáng sớm đến khuya.",
        "Giấy tờ gửi đi cần đóng dấu rõ ràng ở góc phải.",
    ]

    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    seen_texts = {t for _, t in train_lines}
    extra_texts = []
    attempts = 0

    while len(orig_train) + len(extra_texts) < 1800:
        mode = attempts % 4
        attempts += 1
        if mode == 0:
            h, m = rng.randint(0, 23), rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
            gate = rng.choice(["A", "B", "G", "K", "L", "Q", "S"])
            num = rng.randint(1, 99)
            cand = f"{rng.choice(subjects)} {rng.choice(actions)} {rng.choice(places)} {gate}{num} lúc {h}:{m:02d}!"
        elif mode == 1:
            price = rng.randint(1, 98)
            kg = f"{rng.randint(0, 9)},{rng.randint(1, 9)}"
            cand = f"Kiện hàng số {rng.randint(10, 99)} nặng {kg} kg, có giá {price} €."
        elif mode == 2:
            base_s = rng.choice(diacritic_phrases)
            tag = str(rng.randint(1, 99))
            cand = f"Mục {tag}: {base_s}"
        else:
            code = f"{rng.choice('BGKLQS')}-{rng.randint(10, 99)}"
            cand = f"{rng.choice(subjects)} {rng.choice(tails)} {code} ({rng.randint(1, 9)},{rng.randint(0, 9)} €)?"
        cand = unicodedata.normalize("NFC", cand)
        if cand not in forbidden and cand not in seen_texts:
            seen_texts.add(cand)
            extra_texts.append(cand)

    idx = len(orig_train)
    for text in extra_texts:
        idx += 1
        fname = f"{idx:04d}.png"
        pt = 24 + (idx % 7)
        dx = 24 + ((idx * 13) % 96)
        dy = ((idx % 5) - 2) + 22
        fpath = main_font if (idx % 3 != 0) else alt_fonts[idx % len(alt_fonts)]
        font = ImageFont.truetype(str(fpath), pt)
        im = Image.new("L", (1200, 80), 255)
        draw = ImageDraw.Draw(im)
        draw.text((dx, dy), text, fill=0, font=font)
        if idx % 4 == 1:
            im = im.filter(ImageFilter.GaussianBlur(0.4))
        if idx % 5 == 2:
            arr = np.asarray(im, dtype=np.float32) + np_rng.normal(0.0, 6.0, (80, 1200))
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
        im.save(out_dir / "train" / fname, compress_level=1)
        if idx % 300 == 0:
            print(f"progress: {idx}/1800", flush=True)
        train_lines.append((f"data/lines_vi/train/{fname}", text))

    (out_dir / "train.tsv").write_text(
        "\n".join(f"{r}\t{t}" for r, t in train_lines) + "\n",
        encoding="utf-8",
    )

    ctr = Counter(c for _, t in train_lines for c in t)
    needed = sorted({c for t in forbidden for c in t})
    min_char, min_cnt = min(((c, ctr[c]) for c in needed), key=lambda x: x[1])
    overlap = seen_texts & forbidden
    assert not overlap, f"Chevauchement détecté: {overlap}"
    print(f"DATA_V3_OK: train={len(train_lines)}, val={len(val_rows)}, test={len(test_rows)}, alphabet={len(ctr)}, min_val_test_char=({min_char!r}: {min_cnt})")


if __name__ == "__main__":
    main()
