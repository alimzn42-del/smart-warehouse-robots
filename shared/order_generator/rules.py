"""The 24 validity rules of shared/data_contract.md, section 9."""
import math
SUPPORTED_VERSIONS = {"0.4"}
CONTRACT_VERSION = "0.4"
REQUIRED_FIELDS = ["contract_version", "generator", "seed", "box_capacity", "periods", "customers", "events"]
EVENT_FIELDS = {
    "order_placed": {"order_id", "customer_id", "color_lab", "containers_requested", "pickup_time_s"},
    "box_arrived": {"order_id", "box_index", "containers"},
    "order_completed": {"order_id", "total_boxes", "containers_filled"},
    "customer_arrived": {"order_id"},
}

def is_int(x): return isinstance(x, int) and not isinstance(x, bool)
def is_number(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
def _capacity(s):
    cap = s.get("box_capacity")
    return cap if is_int(cap) and cap >= 1 else None
def _customers(s):
    c = s.get("customers")
    return c if isinstance(c, list) else []
def _events(s):
    e = s.get("events")
    return e if isinstance(e, list) else []
def _well_formed(ev):
    return (isinstance(ev, dict) and set(ev) == {"time_s", "type", "data"} and isinstance(ev["type"], str) and ev["type"] in EVENT_FIELDS and isinstance(ev["data"], dict) and set(ev["data"]) == EVENT_FIELDS[ev["type"]])
def _of_type(s, typ):
    return [(i, ev) for i, ev in enumerate(_events(s)) if _well_formed(ev) and ev["type"] == typ]
def _first_placed(s):
    first = {}
    for i, ev in _of_type(s, "order_placed"):
        oid = ev["data"]["order_id"]
        if is_int(oid) and oid not in first: first[oid] = i
    return first
def _requested(s):
    req = {}
    for _, ev in _of_type(s, "order_placed"):
        oid = ev["data"]["order_id"]
        if is_int(oid) and oid not in req: req[oid] = ev["data"]["containers_requested"]
    return req
def _box_positions(s):
    pos = {}
    for i, ev in _of_type(s, "box_arrived"):
        oid = ev["data"]["order_id"]
        if is_int(oid): pos.setdefault(oid, []).append(i)
    return pos

def rule_01(s): return [f"missing fields {[k for k in REQUIRED_FIELDS if k not in s]}"] if [k for k in REQUIRED_FIELDS if k not in s] else []
def rule_02(s):
    if "contract_version" not in s: return []
    v = s["contract_version"]
    return [] if isinstance(v, str) and v in SUPPORTED_VERSIONS else [f"unsupported contract_version {v!r}"]
def rule_03(s):
    if "generator" not in s: return []
    g = s["generator"]
    if not isinstance(g, dict): return ["generator must be an object"]
    out = []
    for key in ("name", "version"):
        if not isinstance(g.get(key), str) or not g.get(key): out.append(f"generator.{key} must be a non-empty string")
    if not isinstance(g.get("settings"), dict): out.append("generator.settings must be an object")
    return out
def rule_04(s): return ["seed must be an int >= 0"] if "seed" in s and not (is_int(s["seed"]) and s["seed"] >= 0) else []
def rule_05(s): return ["box_capacity must be an int >= 1"] if "box_capacity" in s and _capacity(s) is None else []
def rule_06(s):
    if "periods" not in s: return []
    p = s["periods"]
    if not isinstance(p, list) or not p: return ["periods must be a non-empty list"]
    out, starts = [], []
    for i, entry in enumerate(p):
        if (not isinstance(entry, dict) or entry.get("name") not in ("calm", "peak") or not is_number(entry.get("start_time_s"))):
            out.append(f"periods[{i}] needs name (calm/peak) and numeric start_time_s")
        else: starts.append(entry["start_time_s"])
    if starts and starts[0] != 0: out.append("first start_time_s must be 0")
    if any(b <= a for a, b in zip(starts, starts[1:])): out.append("start times must strictly increase")
    return out
def rule_07(s): return [f"{key} must be a list" for key in ("customers", "events") if key in s and not isinstance(s[key], list)]
def rule_08(s):
    out = []
    def scan(obj, path):
        if isinstance(obj, float) and not math.isfinite(obj): out.append(f"non-finite number at {path}")
        elif isinstance(obj, dict):
            for k, v in obj.items(): scan(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj): scan(v, f"{path}[{i}]")
    scan(s, "scenario")
    return out
def rule_09(s):
    out, seen = [], set()
    for i, c in enumerate(_customers(s)):
        if not isinstance(c, dict): out.append(f"customers[{i}] must be an object"); continue
        cid = c.get("customer_id")
        if not (is_int(cid) and cid > 0): out.append(f"customers[{i}].customer_id must be an int > 0")
        elif cid in seen: out.append(f"customer_id {cid} is not unique")
        else: seen.add(cid)
        if not isinstance(c.get("name"), str) or not c.get("name"): out.append(f"customers[{i}].name must be a non-empty string")
    return out
def rule_10(s):
    out, last = [], None
    for i, ev in enumerate(_events(s)):
        if not isinstance(ev, dict) or "time_s" not in ev: continue
        t = ev["time_s"]
        if not is_number(t): out.append(f"events[{i}]: time_s must be a finite number"); continue
        if t < 0: out.append(f"events[{i}]: time_s must be >= 0")
        if last is not None and t < last: out.append(f"events[{i}]: time_s goes backwards")
        last = t
    return out
def rule_11(s):
    """type is one of the four types; data has exactly its fields.
    Field *types* are checked by the per-field rules 12-23."""
    out = []
    for i, ev in enumerate(_events(s)):
        if not isinstance(ev, dict) or set(ev) != {"time_s", "type", "data"}: out.append(f"events[{i}] must have exactly time_s, type and data"); continue
        typ = ev["type"]
        if not isinstance(typ, str) or typ not in EVENT_FIELDS: out.append(f"events[{i}]: unknown type {typ!r}"); continue
        if not isinstance(ev["data"], dict) or set(ev["data"]) != EVENT_FIELDS[typ]: out.append(f"events[{i}]: data of {typ} must have exactly {sorted(EVENT_FIELDS[typ])}")
    return out
def rule_12(s):
    out, last = [], 0
    for i, ev in _of_type(s, "order_placed"):
        oid = ev["data"]["order_id"]
        if not (is_int(oid) and oid > 0): out.append(f"events[{i}]: order_id must be an int > 0"); continue
        if oid <= last: out.append(f"events[{i}]: order_id {oid} must be unique and increasing")
        last = max(last, oid)
    return out
def rule_13(s):
    ids = {c["customer_id"] for c in _customers(s) if isinstance(c, dict) and is_int(c.get("customer_id"))}
    out = []
    for i, ev in _of_type(s, "order_placed"):
        cid = ev["data"]["customer_id"]
        if not (is_int(cid) and cid in ids): out.append(f"events[{i}]: customer_id {cid!r} not in customers")
    return out
def rule_14(s):
    out = []
    for i, ev in _of_type(s, "order_placed"):
        lab = ev["data"]["color_lab"]
        if not isinstance(lab, list) or len(lab) != 3 or not all(is_number(x) for x in lab): out.append(f"events[{i}]: color_lab must be 3 numbers"); continue
        L, a, b = lab
        if not (0 <= L <= 100 and -128 <= a <= 127 and -128 <= b <= 127): out.append(f"events[{i}]: color_lab out of range")
    return out
def rule_15(s): return [f"events[{i}]: containers_requested must be an int >= 1" for i, ev in _of_type(s, "order_placed") if not (is_int(ev["data"]["containers_requested"]) and ev["data"]["containers_requested"] >= 1)]
def rule_16(s):
    out = []
    for i, ev in _of_type(s, "order_placed"):
        t, pk = ev["time_s"], ev["data"]["pickup_time_s"]
        if is_number(t) and not (is_number(pk) and pk > t): out.append(f"events[{i}]: pickup_time_s must be a number > time_s")
    return out
def rule_17(s):
    first = _first_placed(s)
    out = []
    for i, ev in _of_type(s, "box_arrived"):
        oid = ev["data"]["order_id"]
        p = first.get(oid) if is_int(oid) else None
        if p is None or p > i: out.append(f"events[{i}]: order {oid!r} has no earlier order_placed")
    return out
def rule_18(s):
    out, count = [], {}
    for i, ev in _of_type(s, "box_arrived"):
        oid = ev["data"]["order_id"]
        if not is_int(oid): continue
        expected = count.get(oid, 0) + 1
        idx = ev["data"]["box_index"]
        if not is_int(idx) or idx != expected: out.append(f"events[{i}]: box_index must be {expected}")
        count[oid] = expected
    return out
def rule_19(s):
    cap = _capacity(s)
    if cap is None: return []
    out = []
    for i, ev in _of_type(s, "box_arrived"):
        n = ev["data"]["containers"]
        if not (is_int(n) and 1 <= n <= cap): out.append(f"events[{i}]: containers must be an int in 1..{cap}")
    return out
def rule_20(s):
    cap = _capacity(s)
    if cap is None: return []
    per_order = {}
    for i, ev in _of_type(s, "box_arrived"):
        oid, n = ev["data"]["order_id"], ev["data"]["containers"]
        if is_int(oid) and is_int(n): per_order.setdefault(oid, []).append((i, n))
    out = []
    for oid, boxes in per_order.items():
        for i, n in boxes[:-1]:
            if n != cap: out.append(f"events[{i}]: box of order {oid} is not full but is not the last box")
    return out
def rule_21(s):
    cap = _capacity(s)
    requested = _requested(s)
    positions = _box_positions(s)
    out, seen = [], {}
    for i, ev in _of_type(s, "order_completed"):
        d = ev["data"]
        oid = d["order_id"]
        if not is_int(oid) or oid not in requested: out.append(f"events[{i}]: order {oid!r} has no order_placed"); continue
        seen[oid] = seen.get(oid, 0) + 1
        if seen[oid] > 1: out.append(f"events[{i}]: more than one order_completed for order {oid}"); continue
        boxes = positions.get(oid, [])
        if any(b > i for b in boxes): out.append(f"events[{i}]: box_arrived of order {oid} comes after order_completed")
        if not is_int(d["total_boxes"]) or d["total_boxes"] != len(boxes): out.append(f"events[{i}]: total_boxes must equal the number of box_arrived events ({len(boxes)})")
        req = requested[oid]
        if cap is not None and is_int(req) and req >= 1 and len(boxes) != -(-req // cap): out.append(f"events[{i}]: number of boxes must be ceil(containers_requested / box_capacity)")
    return out
def rule_22(s):
    requested = _requested(s)
    sums = {}
    for _, ev in _of_type(s, "box_arrived"):
        oid, n = ev["data"]["order_id"], ev["data"]["containers"]
        if is_int(oid) and is_int(n): sums[oid] = sums.get(oid, 0) + n
    out = []
    for i, ev in _of_type(s, "order_completed"):
        d = ev["data"]
        oid = d["order_id"]
        if not is_int(oid) or oid not in requested: continue
        total = sums.get(oid, 0)
        if not is_int(d["containers_filled"]) or d["containers_filled"] != total: out.append(f"events[{i}]: containers_filled must equal the sum of its boxes ({total})")
        if is_int(requested[oid]) and total != requested[oid]: out.append(f"events[{i}]: boxes hold {total} containers, order asked for {requested[oid]}")
    return out
def rule_23(s):
    first = _first_placed(s)
    out, seen = [], {}
    for i, ev in _of_type(s, "customer_arrived"):
        oid = ev["data"]["order_id"]
        p = first.get(oid) if is_int(oid) else None
        if p is None or p > i: out.append(f"events[{i}]: order {oid!r} has no earlier order_placed"); continue
        seen[oid] = seen.get(oid, 0) + 1
        if seen[oid] > 1: out.append(f"events[{i}]: more than one customer_arrived for order {oid}")
    return out
def rule_24(s):
    completed = {ev["data"]["order_id"] for _, ev in _of_type(s, "order_completed") if is_int(ev["data"]["order_id"])}
    arrived = {ev["data"]["order_id"] for _, ev in _of_type(s, "customer_arrived") if is_int(ev["data"]["order_id"])}
    out = []
    for oid in sorted(_requested(s)):
        if oid not in completed: out.append(f"order {oid} has no order_completed")
        if oid not in arrived: out.append(f"order {oid} has no customer_arrived")
    return out

ALL_RULES = [(1, rule_01), (2, rule_02), (3, rule_03), (4, rule_04), (5, rule_05), (6, rule_06), (7, rule_07), (8, rule_08), (9, rule_09), (10, rule_10), (11, rule_11), (12, rule_12), (13, rule_13), (14, rule_14), (15, rule_15), (16, rule_16), (17, rule_17), (18, rule_18), (19, rule_19), (20, rule_20), (21, rule_21), (22, rule_22), (23, rule_23), (24, rule_24)]
