"""Benchmark 8 bảng cho prophetpack-lab.

Bảng 1-4 và 8 là chính xác (Fraction, liệt kê/DP).  Bảng 5-7 là mô
phỏng có seed cố định, ghi rõ số trial; chúng đo lãng phí so với cận
dưới ceil(tổng/C) chứ không phải OPT (OPT không tính được ở n lớn).
Chạy: python3 -m benchmarks.bench
"""

import math
import random
import time
from fractions import Fraction
from itertools import combinations_with_replacement, product

from prophetpack.core import (
    adversarial_order,
    best_order,
    expected_random_order,
    harmonic,
    linear_group,
    lower_bound,
    opt_bins,
    pack,
    prophet_expectations,
    slot_pack,
)

C = 12


def f(x):
    return f"{float(x):.4f}"


def table1_random_order():
    print("== Bảng 1: random-order chính xác (DP trạng thái) vs đối kháng ==")
    print("họ                rep  n  OPT  E[BF]   E/OPT   đối-kháng/OPT  E[WF]/OPT")
    for name, base in [("2/3+1/3", [8, 4]), ("3/4+1/4", [9, 3]),
                       ("1/2+1/3+1/6", [6, 4, 2]), ("3/5+2/5 (C=5)", None)]:
        for rep in [2, 4, 6, 8, 12]:
            if base is None:
                items, cap = [3, 2] * rep, 5
            else:
                items, cap = base * rep, C
            opt = rep if base != [6, 4, 2] else rep
            e = expected_random_order(items, cap, "bf")
            adv = adversarial_order(items, cap, "bf")
            ew = expected_random_order(items, cap, "wf")
            print(f"{name:16s} {rep:3d} {len(items):3d} {opt:3d}  {f(e)}  "
                  f"{float(e)/opt:.4f}   {float(adv)/opt:.4f}        {float(ew)/opt:.4f}")
    print()


def table2_prophet_identical():
    print("== Bảng 2: prophet, phân phối đồng nhất, kỳ vọng chính xác ==")
    print("phân phối        n  E[OPT]  BF/OPT  mean-slot/OPT  sample-slot/OPT  sample-home/OPT  harm/OPT")
    fams = [
        ("1/2|1/3", [(6, Fraction(1, 2)), (4, Fraction(1, 2))]),
        ("2/3|1/3", [(8, Fraction(1, 2)), (4, Fraction(1, 2))]),
        ("3/4|1/4", [(9, Fraction(1, 2)), (3, Fraction(1, 2))]),
        ("1|1/2", [(12, Fraction(1, 2)), (6, Fraction(1, 2))]),
        ("2/3(p=1/3)|1/3", [(8, Fraction(1, 3)), (4, Fraction(2, 3))]),
    ]
    for name, dist in fams:
        for n in [4, 6, 8]:
            t = prophet_expectations([dist] * n, C)
            o = float(t["opt"])
            print(f"{name:16s} {n}  {f(t['opt'])}  {float(t['bf'])/o:.4f}  "
                  f"{float(t['mean_slot'])/o:.4f}         {float(t['sample_slot'])/o:.4f}           "
                  f"{float(t['sample_home'])/o:.4f}           {float(t['harmonic'])/o:.4f}")
    print()


def table3_prophet_nonidentical():
    print("== Bảng 3: prophet không đồng nhất -- thứ tự phân phối ==")
    print("cấu hình                      E[OPT]  BF/OPT  mean/OPT  sample-slot/OPT  home/OPT")
    A = [(8, Fraction(1, 2)), (4, Fraction(1, 2))]   # 2/3|1/3
    B = [(6, Fraction(1))]                            # 1/2 chắc chắn
    D = [(9, Fraction(1, 2)), (3, Fraction(1, 2))]   # 3/4|1/4
    configs = [
        ("A x4 rồi B x4", [A] * 4 + [B] * 4),
        ("B x4 rồi A x4", [B] * 4 + [A] * 4),
        ("A,B xen kẽ", [A, B] * 4),
        ("D x4 rồi A x4", [D] * 4 + [A] * 4),
        ("A x4 rồi D x4", [A] * 4 + [D] * 4),
        ("A,D xen kẽ", [A, D] * 4),
    ]
    for name, dists in configs:
        t = prophet_expectations(dists, C)
        o = float(t["opt"])
        print(f"{name:28s}  {f(t['opt'])}  {float(t['bf'])/o:.4f}  "
              f"{float(t['mean_slot'])/o:.4f}    {float(t['sample_slot'])/o:.4f}           "
              f"{float(t['sample_home'])/o:.4f}")
    print()


def table4_moments():
    print("== Bảng 4: cùng moment -- kế hoạch chỉ-biết-mean mù tới đâu ==")
    print("họ (mean đều 1/2)            n  E[OPT]  BF/OPT  mean-slot/OPT  sample-slot/OPT")
    fams = [
        ("1/2 chắc chắn", [(6, Fraction(1))], C, 8),
        ("2/3|1/3", [(8, Fraction(1, 2)), (4, Fraction(1, 2))], C, 8),
        ("3/4|1/4", [(9, Fraction(1, 2)), (3, Fraction(1, 2))], C, 8),
        ("1(p=1/4)|1/3", [(12, Fraction(1, 4)), (4, Fraction(3, 4))], C, 8),
    ]
    for name, dist, cap, n in fams:
        t = prophet_expectations([dist] * n, cap)
        o = float(t["opt"])
        print(f"{name:28s}  {n}  {f(t['opt'])}  {float(t['bf'])/o:.4f}  "
              f"{float(t['mean_slot'])/o:.4f}         {float(t['sample_slot'])/o:.4f}")
    # cùng mean VÀ variance, C=24: {1/4,3/4} đều vs {1/6,1/2,5/6}
    cap = 24
    pair = [
        ("1/4|3/4 (mean+var)", [(6, Fraction(1, 2)), (18, Fraction(1, 2))]),
        ("1/6|1/2|5/6 (mean+var)", [(4, Fraction(9, 32)), (12, Fraction(14, 32)),
                                    (20, Fraction(9, 32))]),
    ]
    for name, dist in pair:
        t = prophet_expectations([dist] * 6, cap)
        o = float(t["opt"])
        print(f"{name:28s}  6  {f(t['opt'])}  {float(t['bf'])/o:.4f}  "
              f"{float(t['mean_slot'])/o:.4f}         {float(t['sample_slot'])/o:.4f}")
    print()


def table5_aos(trials=30):
    print(f"== Bảng 5: AOS mô phỏng seed=11, {trials} trial -- mẫu p-fraction, phần còn lại đối kháng ==")
    print("họ             p      nhỏ-trước BF/slot   ngẫu nhiên BF/slot   lớn-trước BF/slot")
    rng = random.Random(11)
    for name, items in [("2/3+1/3", [8, 4] * 60), ("3/4+1/4", [9, 3] * 60),
                        ("hỗn hợp", [8, 6, 4, 3] * 30), ("1/2+1/3+1/6", [6, 4, 2] * 40)]:
        n = len(items)
        for p in [0.0, 1 / 16, 1 / 8, 1 / 4, 1 / 2]:
            cells = []
            for order in ["small", "random", "large"]:
                bf_tot = slot_tot = 0
                for _ in range(trials):
                    idx = list(range(n))
                    rng.shuffle(idx)
                    s = int(p * n)
                    sample = [items[i] for i in idx[:s]]
                    rest = [items[i] for i in idx[s:]]
                    if order == "small":
                        rest.sort()
                    elif order == "large":
                        rest.sort(reverse=True)
                    else:
                        rng.shuffle(rest)
                    bf_tot += pack(rest, C, "bf")
                    if s == 0:
                        slot_tot += pack(rest, C, "bf")
                    else:
                        plan = sample * max(1, round(len(rest) / s))
                        slot_tot += slot_pack(rest, plan, C)
                cells.append(f"{bf_tot/trials:6.2f}/{slot_tot/trials:6.2f}")
            print(f"{name:14s} {p:.4f}   {cells[0]}        {cells[1]}        {cells[2]}")
    print()


def table6_iid_scaling(trials=20):
    print(f"== Bảng 6: IID mô phỏng seed=7, {trials} trial -- lãng phí trên cận dưới ==")
    print("phân phối        n     LB     NF     Harm    BF    slot-mẫu  slot-G32")
    rng = random.Random(7)
    cap = 60
    gens = [
        ("uniform lưới", lambda r: r.randint(1, 60)),
        ("hai điểm 40/20", lambda r: 40 if r.random() < 0.5 else 20),
        ("nhỏ-nhiều", lambda r: r.choice([6, 10, 12, 15, 20, 30])),
    ]
    for name, gen in gens:
        for n in [60, 240, 960]:
            rows = {k: 0.0 for k in ["lb", "nf", "harm", "bf", "slot", "g32"]}
            for _ in range(trials):
                seq = [gen(rng) for _ in range(n)]
                sample = [gen(rng) for _ in range(n)]
                rows["lb"] += lower_bound(seq, cap)
                rows["nf"] += pack(seq, cap, "nf")
                rows["harm"] += harmonic(seq, cap)
                rows["bf"] += pack(seq, cap, "bf")
                rows["slot"] += slot_pack(seq, sample, cap)
                rows["g32"] += slot_pack(seq, linear_group(sample, 32), cap)
            lb = rows["lb"] / trials
            print(f"{name:16s} {n:4d}  {lb:6.1f}  " +
                  "  ".join(f"{rows[k]/trials - lb:6.2f}" for k in ["nf", "harm", "bf", "slot", "g32"]))
    print()


def table7_grouping(trials=20):
    print(f"== Bảng 7: linear grouping -- độ mịn G và cỡ mẫu (IID uniform, n=480, seed=13, {trials} trial) ==")
    print("cỡ mẫu m   G=1     G=4     G=16    G=64    G=256   thô     BF(không mẫu)  LB")
    rng = random.Random(13)
    cap, n = 60, 480
    for m in [30, 60, 120, 480]:
        rows = {k: 0.0 for k in ["g1", "g4", "g16", "g64", "g256", "raw", "bf", "lb"]}
        for _ in range(trials):
            seq = [rng.randint(1, 60) for _ in range(n)]
            sample = [rng.randint(1, 60) for _ in range(m)]
            scaled = sample * (n // m)
            for key, G in [("g1", 1), ("g4", 4), ("g16", 16), ("g64", 64), ("g256", 256)]:
                rows[key] += slot_pack(seq, linear_group(scaled, G), cap)
            rows["raw"] += slot_pack(seq, scaled, cap)
            rows["bf"] += pack(seq, cap, "bf")
            rows["lb"] += lower_bound(seq, cap)
        lb = rows["lb"] / trials
        print(f"{m:6d}    " + "  ".join(f"{rows[k]/trials - lb:6.2f}" for k in
              ["g1", "g4", "g16", "g64", "g256", "raw", "bf"]) + f"   {lb:.1f}")
    print()


def table8_census():
    print("== Bảng 8: census chính xác n=8, kích thước {1/3,1/2,2/3} ==")
    sizes = [4, 6, 8]
    worst_bf = worst_nf = Fraction(0)
    sum_bf = sum_opt = 0
    count = 0
    for seq in product(sizes, repeat=8):
        opt = opt_bins(list(seq), C)
        worst_bf = max(worst_bf, Fraction(pack(list(seq), C, "bf"), opt))
        worst_nf = max(worst_nf, Fraction(pack(list(seq), C, "nf"), opt))
        sum_bf += pack(list(seq), C, "bf")
        sum_opt += opt
        count += 1
    print(f"dãy: {count}; BF/OPT tệ nhất {worst_bf} = {float(worst_bf):.4f}; "
          f"NF/OPT tệ nhất {worst_nf} = {float(worst_nf):.4f}; "
          f"trung bình BF {sum_bf/count:.4f} vs OPT {sum_opt/count:.4f}")
    worst_ro = Fraction(0)
    arg = None
    for items in combinations_with_replacement(sizes, 8):
        opt = opt_bins(list(items), C)
        ratio = expected_random_order(list(items), C, "bf") / opt
        if ratio > worst_ro:
            worst_ro, arg = ratio, items
    print(f"đa tập: E[random-order BF]/OPT tệ nhất {float(worst_ro):.4f} tại {arg}")
    # họ đối kháng cổ điển: nhỏ trước
    for rep in [3, 6, 12]:
        seq = [4] * rep + [8] * rep
        print(f"nhỏ-trước 1/3 x{rep} rồi 2/3 x{rep}: BF {pack(seq, C, 'bf')} "
              f"OPT {opt_bins(seq, C) if rep <= 6 else rep} "
              f"slot-kế-hoạch-đúng {slot_pack(seq, [8, 4] * rep, C)}")
    print()


if __name__ == "__main__":
    t0 = time.time()
    table1_random_order()
    table2_prophet_identical()
    table3_prophet_nonidentical()
    table4_moments()
    table5_aos()
    table6_iid_scaling()
    table7_grouping()
    table8_census()
    print(f"tổng thời gian benchmark: {time.time() - t0:.1f} giây")
