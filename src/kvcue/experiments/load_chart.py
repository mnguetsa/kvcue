"""Self-contained paired TTFT chart. Expand a condition to see individual seeds."""

from math import ceil

_STYLE = """
*{box-sizing:border-box}
body{margin:0 auto;padding:30px 18px;max-width:1060px;background:#f6f7f9;color:#152941;
font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(23px,4vw,36px);line-height:1.15;letter-spacing:-.03em;margin:10px 0}
h2{font-size:19px;margin:32px 0 6px}
p{max-width:78ch;margin:7px 0;color:#455872}
small{font-weight:680;letter-spacing:.08em;color:#466180}
details,.head{background:white;border-bottom:1px solid #dfe6ee;min-width:730px}
section{overflow-x:auto;border-radius:10px;border:1px solid #dfe6ee}
summary,.head{display:grid;grid-template-columns:88px 140px 70px 70px 1fr 85px 65px;
align-items:center;text-align:right;padding:9px 14px;cursor:pointer;gap:8px}
summary::-webkit-details-marker{display:none}
summary:hover,details[open] summary{background:#e8eff7}
summary span:first-child,.head span:first-child{text-align:left}
summary span:first-child:before{content:"+ ";color:#496485}
details[open] summary span:first-child:before{content:"− "}
.head{font-size:13px;font-weight:600;color:#455872;cursor:auto}
.plot{position:relative;border-radius:4px;
background:linear-gradient(to right,#e5f4ef 49.8%,#405775 49.8% 50.2%,#fff0e8 50.2%);height:16px}
i{height:100%;position:absolute}
b{font-weight:650}
table{width:100%;border-spacing:0;font-size:13px;text-align:right}
td,th{padding:5px 15px;white-space:nowrap}th{font-weight:600}
a{color:#185482}
"""


def chart(rows):
    limit = max(1, ceil(max(abs(row["means"]["delta"]) for row in rows)))
    page = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>KVCue · Local load study</title><style>{_STYLE}</style><body>",
        "<small>KVCUE &nbsp; / &nbsp; LOCAL BLIS SIMULATION</small>",
        "<h1>How client hints change time to first token</h1>",
        "<p>Each row compares mean per-seed foreground p95 in milliseconds. "
        "Green bars point left when hints help. Orange bars point right when hints add time. "
        f"The scale runs from −{limit} to +{limit} ms.</p>",
        "<p>Gap is the nominal spacing of foreground arrivals in ms. A smaller gap adds load. "
        "A/B shows engine busy time without hints. Wins counts seeds with a lower p95. "
        "Expand any row to inspect the paired runs.</p>",
    ]
    previous = None
    for row in rows:
        group = row["policy"], row["shape"]
        if group != previous:
            if previous:
                page.append("</section>")
            title = "Cache-aware" if group[0] == "cache-aware" else "Load and queue only"
            page.append(
                f"<h2>{title} · {group[1]} background traffic</h2>"
                '<section><div class="head"><span>Gap</span><span>A/B busy</span>'
                "<span>Off</span><span>On</span><span>Faster ← → Slower</span>"
                "<span>Δ p95</span><span>Wins</span></div>"
            )
            previous = group
        result = row["means"]
        off, on, delta = result["off"], result["on"], result["delta"]
        width = 50 * abs(delta) / limit
        color, side = ("#00755f", "right") if delta < 0 else ("#b94914", "left")
        key = "burst" if row["burst"] else str(row["gap_ms"])
        gap = "125 burst" if row["burst"] else key
        page.append(
            f"<details><summary><span>{gap}</span>"
            f"<span>{off['busy_a']:.1f}% / {off['busy_b']:.1f}%</span>"
            f"<span>{off['p95']:.2f}</span><span>{on['p95']:.2f}</span>"
            '<span class="plot">'
            f'<i style="background:{color};{side}:50%;width:{width}%"></i></span>'
            f'<b style="color:{color}">{delta:+.2f}</b><span>{result["faster"]}/'
            f"{len(row['pairs'])}</span></summary>"
            "<table><thead><tr><th>Seed</th><th>Off</th><th>On</th><th>Δ p95</th>"
            "<th>Δ p99</th><th>Δ unhinted p95</th><th>Δ prefill tokens</th></tr></thead><tbody>"
        )
        for pair in row["pairs"]:
            a, b = pair["off"], pair["on"]
            seed = pair["seed"]
            folder = f"{group[0]}/{group[1]}/{key}/{seed}"
            page.append(
                f'<tr><td>{seed}</td><td><a href="{folder}/off/report.md">{a["p95"]:.2f}</a></td>'
                f'<td><a href="{folder}/on/report.md">{b["p95"]:.2f}</a></td>'
                f"<td>{b['p95'] - a['p95']:+.2f}</td><td>{b['p99'] - a['p99']:+.2f}</td>"
                f"<td>{b['held_out_p95'] - a['held_out_p95']:+.2f}</td>"
                f"<td>{b['total_prefill'] - a['total_prefill']:+,}</td></tr>"
            )
        page.append("</tbody></table></details>")
    page.append(
        "</section><p>Seed links open the full replay including background traffic. "
        "The chart excludes background jobs and primers from foreground percentiles. "
        "The unhinted group is every seventh foreground request. "
        "These are modeled engine timings.</p></body></html>"
    )
    return "\n".join(page)
