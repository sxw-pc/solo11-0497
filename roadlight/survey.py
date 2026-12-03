from . import lighting
from .model import active, integer, interval, point, require, text

EVENTS = {'zone', 'calibration', 'withdraw', 'measure'}


def measurement(view, data, samples):
    readings = {}
    for sample in data['readings']:
        xy = tuple(point(sample['xy']))
        require(xy not in readings, '实测坐标重复')
        readings[xy] = integer(sample['value'], 0)
    require(readings, '至少提供一个实测值')
    calibration = text(data['calibration'])
    view.need('calibration', calibration)
    combination = data['combination']
    require(isinstance(combination, list), '现场组合必须为列表')
    names = set()
    for entry in combination:
        require(isinstance(entry, list) and len(entry) == 3, '现场组合项须包含灯位、配置、档位')
        name, config, level = entry
        require(text(name) not in names, '现场灯位重复')
        text(config)
        integer(level, 0, 1000)
        names.add(name)
    forecast = lighting.predict(view, samples)
    return {'calibration': calibration, 'combination': sorted(combination),
            'observed_receipts': forecast['receipts'], 'observed_combination': forecast['combination'],
            'readings': [{'xy': list(xy), 'value': value} for xy, value in sorted(readings.items())]}


def trust(view, evidence, samples):
    when = evidence['effective']
    historical = view.at(when)
    cal = historical.get('calibration', evidence['calibration'])
    reasons = []
    if cal is None or not active(cal, when):
        reasons.append('校准未覆盖测量时刻')
    for _, withdrawal in view.at('9999').history('withdrawal'):
        if withdrawal['calibration'] == evidence['calibration'] and active(withdrawal, when):
            reasons.append('校准在该时刻失信')
            break
    forecast = lighting.predict(historical, samples)
    if not forecast['operating'] or evidence['combination'] != forecast['combination']:
        reasons.append('现场组合与实际运行不符')
    return reasons, forecast['receipts']


def apply(view, kind, key, rule, data, version):
    require('/' not in key, '对象标识不能含斜杠')
    if kind == 'zone':
        require(not any(row['rule'] == rule for _, row in view.at('9999').history('zone', key)), '服务区规则版本不可改写')
        start, end = interval(data)
        require(view.when == start, '服务区规则登记时点须为生效起点')
        cells, coordinates = {}, set()
        for name, cell in data['cells'].items():
            require('/' not in text(name), '网格标识不能含斜杠')
            xy = point(cell['xy'])
            require(tuple(xy) not in coordinates, '网格坐标重复')
            coordinates.add(tuple(xy))
            require(cell['kind'] in {'交叉口', '人行道', '路段'}, '网格类别无效')
            samples = [point(x) for x in cell['samples']]
            require(samples and len({tuple(x) for x in samples}) == len(samples), '网格取样点为空或重复')
            flags = {flag: cell.get(flag, False) for flag in ('exempt', 'allow_dark', 'forbid_dark')}
            require(all(type(value) is bool for value in flags.values()), '网格标志必须为布尔值')
            require(not flags['exempt'] or (flags['allow_dark'] and not flags['forbid_dark']), '豁免点须在允许暗区内')
            cells[name] = {'kind': cell['kind'], 'xy': xy, 'samples': samples, **flags}
        require(cells and any(not item['exempt'] for item in cells.values()), '须有照度与均匀度必测点')
        bounds = {field: integer(data[field], 0, 1000 if field == 'uniformity' else None)
                  for field in ('minimum', 'uniformity', 'junction_min', 'dark_threshold', 'dark_area')}
        view.put('zone', key, {'rule': rule, 'start': start, 'end': end, 'cells': cells, **bounds})
        return {'status': '服务区已登记'}
    if kind == 'calibration':
        require(version == 1, '仪表校准版本不可改写')
        start, end = interval(data)
        require(view.when == start, '校准登记时点须为有效起点')
        view.put('calibration', key, {'start': start, 'end': end, 'instrument': text(data['instrument']), 'rule': rule})
        return {'status': '校准已登记'}
    if kind == 'withdraw':
        require(version == 1, '撤回声明须使用新标识')
        start, end = interval(data)
        calibration = text(data['calibration'])
        view.at('9999').need('calibration', calibration)
        view.put('withdrawal', key, {'start': start, 'end': end, 'calibration': calibration, 'reason': text(data['reason'])})
        view.edge(f'校准/{calibration}', f'撤回/{key}', '授信撤回')
        return {'status': '撤回已登记', 'revisit': start}
    zone_id, cell_id = text(data['zone']), text(data['cell'])
    zone = view.need('zone', zone_id)
    require(active(zone, view.when) and zone['rule'] == rule and cell_id in zone['cells'], '实测不适用该服务区规则或网格')
    previous = view.at('9999').get('road', key)
    require(previous is None or (previous['zone'], previous['cell'], previous['effective']) ==
            (zone_id, cell_id, view.when), '实测更正须保留原网格与测量时刻')
    evidence = measurement(view, data, zone['cells'][cell_id]['samples'])
    view.put('road', key, evidence | {'zone': zone_id, 'cell': cell_id, 'rule': rule})
    view.edge(f"校准/{evidence['calibration']}", f'实测/{view.seq}', '授信')
    return {'status': '实测已归档'}


def dark_regions(zone, dark):
    coordinates = {tuple(zone['cells'][name]['xy']): name for name in dark}
    regions = []
    while coordinates:
        seed = min(coordinates)
        todo, members = [seed], [coordinates.pop(seed)]
        while todo:
            x, y = todo.pop()
            for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if neighbor in coordinates:
                    todo.append(neighbor)
                    members.append(coordinates.pop(neighbor))
        permitted = len(members) <= zone['dark_area'] and all(zone['cells'][name]['allow_dark'] and
                    not zone['cells'][name]['forbid_dark'] for name in members)
        regions.append({'cells': sorted(members), 'area': len(members), 'passed': permitted,
                        'coordinates': [zone['cells'][name]['xy'] for name in sorted(members)]})
    return regions


def cell_evidence(view, zone, zone_key, name, cell, evidence=None, combination_window=True):
    """按道路实测的校准、现场组合与本轮运行规则收集一个网格的可信读数。

    巡测单只用于暗区处置，校准与现场组合核对照旧，但不套用道路验收的
    “本轮实际运行”时间窗（巡测派点本身不是灯具运行边界）。
    """
    if evidence is None:
        evidence = view.all('road')
    forecast = lighting.predict(view, cell['samples'])
    values, rejected, outside = {}, [], []
    since = lighting.combination_since(view, f'道路/{zone_key}/{name}') if combination_window else None
    expected = {tuple(xy) for xy in cell['samples']}
    candidates = sorted(((eid, item) for eid, item in evidence.items() if item['zone'] == zone_key
                         and item['cell'] == name and item['rule'] == zone['rule']),
                        key=lambda row: (row[1]['effective'], row[1]['seq']))
    for eid, item in candidates:
        reasons, receipts = trust(view, item, cell['samples'])
        if item['combination'] != forecast['combination']:
            reasons.append('实测组合与当前网格不符')
        elif since and item['effective'] < since:
            reasons.append('实测早于本轮实际运行')
        if reasons:
            rejected.append({'id': eid, 'seq': item['seq'], 'reasons': reasons})
        for sample in item['readings']:
            xy = tuple(sample['xy'])
            if xy not in expected:
                outside.append({'cell': name, 'id': eid, 'seq': item['seq'], **sample})
            elif not reasons:
                values[xy] = {**sample, 'id': eid, 'seq': item['seq'], 'receipts': receipts,
                              'calibration': item['calibration']}
    return {'values': values, 'rejected': rejected, 'outside': outside,
            'combination': forecast['combination'], 'candidates': candidates}


def refresh(view, key):
    zone = view.need('zone', key)
    if not active(zone, view.when):
        return
    old = view.get('acceptance', key)
    evidence = view.all('road')
    cells, missing, outside, rejected, required, dark = {}, [], [], [], [], []
    any_evidence = False
    for name, cell in zone['cells'].items():
        gathered = cell_evidence(view, zone, key, name, cell, evidence)
        any_evidence = any_evidence or bool(gathered['candidates'])
        values, rejected_rows, outside_rows = gathered['values'], gathered['rejected'], gathered['outside']
        rejected.extend(rejected_rows)
        outside.extend(outside_rows)
        expected = {tuple(xy) for xy in cell['samples']}
        absent = expected - values.keys()
        missing.extend({'cell': name, 'xy': list(xy)} for xy in sorted(absent))
        measured = [sample['value'] for sample in values.values()]
        if not cell['exempt']:
            required.extend(measured)
        if any(value < zone['dark_threshold'] for value in measured):
            dark.append(name)
        cells[name] = {'values': list(values.values()), 'combination': gathered['combination']}
    regions = dark_regions(zone, dark)
    minimum = uniformity = mean = None
    if missing:
        previously_signed = any(row['status'] in ('合格', '待重测') for _, row in view.history('acceptance', key))
        status = '待重测' if previously_signed else '缺证' if any_evidence else '待采样'
    else:
        lowest, total, count = min(required), sum(required), len(required)
        mean = {'sum': total, 'count': count}
        minimum = {'value': lowest, 'threshold': zone['minimum'], 'passed': total > 0 and lowest >= zone['minimum']}
        uniformity = {'value': lowest * count * 1000 // total if total else None,
                      'threshold': zone['uniformity'], 'passed': total > 0 and lowest * count * 1000 >= zone['uniformity'] * total}
        status = '合格' if minimum['passed'] and uniformity['passed'] and all(r['passed'] for r in regions) else '不合格'
    payload = {'status': status, 'rule': zone['rule'], 'rule_seq': zone['seq'], 'cells': cells, 'missing': missing,
               'outside': outside, 'rejected': rejected, 'minimum': minimum, 'mean': mean,
               'uniformity': uniformity, 'dark_regions': regions}
    if old is not None and all(old.get(k) == v for k, v in payload.items()):
        return
    view.put('acceptance', key, payload)
    for cell in cells.values():
        for reading in cell['values']:
            view.edge(f"实测/{reading['seq']}", f'验收/{key}', '道路裁定')
            for seq in reading['receipts']:
                view.edge(f'运行/{seq}', f'验收/{key}', '现场组合')
