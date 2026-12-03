"""限次暗区巡测单与自适应派点裁决。"""

from . import survey
from .model import active, integer, point, require, text

EVENTS = {'patrol', 'patrol_dispatch', 'patrol_return'}

MAX_POINTS = 10
MAX_QUOTA = 4
POLICY = '禁暗优先'

# 固定取舍：先比整棵取样安排能判定的情形数，再按可判定情形类别排序，平局走稳定顺序。
# 禁暗优先：优先覆盖禁暗格（含不允许暗区格）违规，其次仅因连片面积超限，最后无超限。
POLICY_RANK = ('forbid', 'area', 'clear')


def _points(zone):
    """每个必测坐标以 网格/坐标 为稳定标识，最多十个。"""
    points, point_order = {}, []
    for cell_name in sorted(zone['cells'], key=lambda name: tuple(zone['cells'][name]['xy'])):
        cell = zone['cells'][cell_name]
        keys = []
        for xy in sorted({tuple(sample) for sample in cell['samples']}):
            key = f'{cell_name}/{xy[0]},{xy[1]}'
            points[key] = (cell_name, xy)
            point_order.append(key)
            keys.append(key)
        cell['__patrol_points'] = keys
    return points, point_order


def _cell_state(zone, values, cell_name, cell):
    """沿用原暗区规则：有一个可信点低于阈值即暗格；无可信读数的点仍可能在阈值两侧。"""
    cell_values = values[cell_name]
    unknown = [key for key in cell['__patrol_points']
               if points_xy(key) not in cell_values]
    is_dark = any(reading['value'] < zone['dark_threshold'] for reading in cell_values.values())
    return {'unknown': unknown, 'fixed_dark': is_dark}


def points_xy(key):
    cell_name, coord = key.split('/')
    x, y = coord.split(',')
    return int(x), int(y)


def _region_violation(zone, dark_names):
    """返回该明暗补全下每个超限连片暗区的违规类别。"""
    violations = []
    for region in survey.dark_regions(zone, dark_names):
        if region['passed']:
            continue
        kind = 'forbid' if any(zone['cells'][name]['forbid_dark'] or not zone['cells'][name]['allow_dark']
                               for name in region['cells']) else 'area'
        violations.append({'kind': kind, 'region': region})
    return violations


def _completions(zone, states):
    """枚举与手上证据相容的全部明暗补全（无未定点时只有一种）。"""
    unknown_points = [key for state in states.values() for key in state['unknown']]
    fixed_dark = {name for name, state in states.items() if state['fixed_dark']}
    results = []
    for mask in range(1 << len(unknown_points)):
        extra_dark = {unknown_points[index].split('/')[0]
                      for index in range(len(unknown_points)) if mask & (1 << index)}
        dark = sorted(fixed_dark | extra_dark)
        violations = _region_violation(zone, dark)
        if violations:
            kind = 'forbid' if any(item['kind'] == 'forbid' for item in violations) else 'area'
            verdict = '超限'
        else:
            kind, verdict = 'clear', '不超限'
        results.append({'dark_cells': dark, 'verdict': verdict, 'kind': kind, 'violations': violations})
    return results


def _verdict(completions):
    if all(item['verdict'] == '超限' for item in completions):
        return '超限'
    if all(item['verdict'] == '不超限' for item in completions):
        return '不超限'
    return '待查'


def _advance(mask, index, is_dark):
    """状态位：每个点两位——已测位（2i）与暗值位（2i+1）。"""
    return mask | (1 << (2 * index)) | ((1 << (2 * index + 1)) if is_dark else 0)


def _state_from_mask(zone, point_order, mask):
    states = {}
    for cell_name, cell in zone['cells'].items():
        unknown, fixed_dark = [], False
        for key in cell['__patrol_points']:
            index = point_order.index(key)
            if not mask & (1 << (2 * index)):
                unknown.append(key)
            elif mask & (1 << (2 * index + 1)):
                fixed_dark = True
        states[cell_name] = {'unknown': unknown, 'fixed_dark': fixed_dark}
    return states


def _build_decide_table(zone, point_order):
    """预算每个可达状态的判定类别：forbid / area / clear / None（待查）。"""
    decide = {}

    def walk(mask):
        if mask in decide:
            return
        completions = _completions(zone, _state_from_mask(zone, point_order, mask))
        verdict = _verdict(completions)
        decide[mask] = None if verdict == '待查' else completions[0]['kind']
        if verdict == '待查':
            for index, key in enumerate(point_order):
                if not mask & (1 << (2 * index)):
                    walk(_advance(mask, index, True))
                    walk(_advance(mask, index, False))

    walk(0)
    return decide


def _solve(point_order, mask, quota, decide, memo):
    """比较整棵限次取样安排，返回（本节点可判定类别，最优安排树）。"""
    cache_key = (mask, quota)
    if cache_key in memo:
        return memo[cache_key]
    if decide[mask] is not None:
        memo[cache_key] = (decide[mask], {'terminal': True, 'reason': '已判定'})
        return memo[cache_key]
    if quota == 0:
        memo[cache_key] = (None, {'terminal': True, 'reason': '额度用完仍待查'})
        return memo[cache_key]
    best = None
    for index, key in enumerate(point_order):
        if mask & (1 << (2 * index)):
            continue
        branch_plans, branch_decided, scores = {}, {}, dict.fromkeys(POLICY_RANK, 0)
        for reading, is_dark in (('dark', True), ('bright', False)):
            kind, plan = _solve(point_order, _advance(mask, index, is_dark), quota - 1, decide, memo)
            branch_plans[reading], branch_decided[reading] = plan, kind
            if kind is not None:
                scores[kind] += 1
        candidate = (scores['forbid'], scores['area'], scores['clear'], -index,
                     {'point': key, 'point_index': index, 'scores': dict(scores),
                      'branches': branch_plans, 'branch_decided': branch_decided})
        if best is None or candidate[:4] > best[:4]:
            best = candidate
    memo[cache_key] = (None, best[4] if best else {'terminal': True, 'reason': '无可派坐标'})
    return memo[cache_key]


def plan_patrol(zone, quota):
    """纯函数：预演整棵限次取样安排，供开立时校验坐标数量。"""
    points, point_order = _points(zone)
    require(point_order and len(point_order) <= MAX_POINTS, '巡测必测坐标为空或超过十个')
    decide = _build_decide_table(zone, point_order)
    memo = {}
    kind, tree = _solve(point_order, 0, quota, decide, memo)
    return {'points': points, 'point_order': point_order, 'decide': decide, 'tree': tree, 'policy': POLICY}


def analyze(zone, projection, quota_used, quota_total):
    """基于当前可信证据给出判定、派点选择及两种读数下还能争取的结论。"""
    points, point_order = projection['points'], projection['point_order']
    states = {name: _cell_state(zone, projection['values'], name, cell)
              for name, cell in zone['cells'].items()}
    completions = _completions(zone, states)
    verdict = _verdict(completions)
    counts = {'forbid': sum(item['kind'] == 'forbid' for item in completions),
              'area': sum(item['kind'] == 'area' for item in completions),
              'clear': sum(item['kind'] == 'clear' for item in completions),
              'total': len(completions)}
    remaining = quota_total - quota_used
    selected, options = None, []
    if verdict == '待查' and remaining > 0:
        decide = _build_decide_table(zone, point_order)
        memo = {}
        mask, measured_now = 0, set()
        for cell_name, state in states.items():
            for xy, reading in projection['values'][cell_name].items():
                key = f'{cell_name}/{xy[0]},{xy[1]}'
                index = point_order.index(key)
                mask = _advance(mask, index, reading['value'] < zone['dark_threshold'])
                measured_now.add(index)
        _, tree = _solve(point_order, mask, remaining, decide, memo)
        selected = tree
        for index, key in enumerate(point_order):
            if index in measured_now:
                continue
            scores, branch_outcomes = dict.fromkeys(POLICY_RANK, 0), {}
            for reading, is_dark in (('dark', True), ('bright', False)):
                kind, _ = _solve(point_order, _advance(mask, index, is_dark), remaining - 1, decide, memo)
                branch_outcomes[reading] = kind
                if kind is not None:
                    scores[kind] += 1
            cell_name, xy = points[key]
            options.append({'point': key, 'point_index': index, 'xy': list(xy), 'cell': cell_name,
                            'scores': dict(scores), 'branch_outcomes': branch_outcomes})
        options.sort(key=lambda row: tuple(-row['scores'][name] for name in POLICY_RANK)
                     + (row['point_index'],))
    return {'verdict': verdict, 'completion_counts': counts, 'states': states,
            'completions': completions, 'remaining_quota': remaining,
            'selected': selected, 'options': options, 'policy': POLICY,
            'points': points, 'point_order': point_order}


def _collect(view, zone, zone_key):
    values, rejected = {}, []
    for name, cell in zone['cells'].items():
        gathered = survey.cell_evidence(view, zone, zone_key, name, cell, combination_window=False)
        values[name] = gathered['values']
        rejected.extend(gathered['rejected'])
    return values, rejected


def project(view, order_key, order):
    zone = view.need('zone', order['zone'])
    # 规则换版或区间结束后旧单只留档，不在新时点重算。
    if not (active(zone, view.when) and zone['rule'] == order['rule']):
        return None, zone, None
    points, point_order = _points(zone)
    values, rejected = _collect(view, zone, order['zone'])
    projection = {'values': values, 'rejected': rejected, 'points': points, 'point_order': point_order}
    states = {name: _cell_state(zone, values, name, cell) for name, cell in zone['cells'].items()}
    completions = _completions(zone, states)
    verdict = _verdict(completions)
    counts = {'forbid': sum(item['kind'] == 'forbid' for item in completions),
              'area': sum(item['kind'] == 'area' for item in completions),
              'clear': sum(item['kind'] == 'clear' for item in completions),
              'total': len(completions)}
    quota_used = len(order['stations'])
    analysis = analyze(zone, projection, quota_used, order['quota']) if verdict == '待查' else None
    pending = any(station['status'] == '已派出待回传' for station in order['stations'])
    if verdict == '超限':
        status = '已出具暗区处置依据'
    elif verdict == '不超限':
        status = '已排除暗区超限'
    elif quota_used >= order['quota'] or pending:
        status = '待查'
    else:
        status = '待查可派点'
    snapshot = {'zone': order['zone'], 'rule': order['rule'], 'rule_seq': zone['seq'],
                'quota': order['quota'], 'quota_used': quota_used,
                'points': {key: {'cell': cell_name, 'xy': list(xy)}
                           for key, (cell_name, xy) in points.items()},
                'point_order': point_order,
                'cells': {name: {'xy': cell['xy'], 'samples': cell['samples'],
                                 'exempt': cell['exempt'], 'allow_dark': cell['allow_dark'],
                                 'forbid_dark': cell['forbid_dark'],
                                 'fixed_dark': states[name]['fixed_dark'],
                                 'unknown_points': states[name]['unknown']}
                          for name, cell in zone['cells'].items()},
                'stations': order['stations'], 'status': status, 'verdict': verdict,
                'completion_counts': counts, 'rejected': rejected,
                'completions': [{'dark_cells': item['dark_cells'], 'verdict': item['verdict'],
                                 'kind': item['kind']} for item in completions],
                'analysis': _analysis_payload(analysis, points)}
    return snapshot, zone, analysis


def _analysis_payload(analysis, points):
    if analysis is None:
        return None
    payload = {'policy': analysis['policy'], 'remaining_quota': analysis['remaining_quota'],
               'completion_counts': analysis['completion_counts'], 'options': analysis['options']}
    selected = analysis['selected']
    if selected:
        key = selected['point']
        cell_name, xy = points[key]
        payload['selected'] = {'point': key, 'point_index': selected['point_index'],
                               'cell': cell_name, 'xy': list(xy), 'scores': selected['scores'],
                               'branches': {reading: _branch_payload(selected['branches'][reading],
                                                                    selected['branch_decided'][reading])
                                            for reading in ('dark', 'bright')}}
    return payload


def _branch_payload(plan, kind):
    return {'decidable': kind, 'next': None if plan.get('terminal') else
            {'point': plan['point'], 'scores': plan['scores'], 'branch_decided': plan['branch_decided']}}


def refresh(view, order_key):
    order = view.get('patrol', order_key)
    if order is None:
        return
    zone = view.get('zone', order['zone'])
    if zone is None or not active(zone, view.when) or zone['rule'] != order['rule']:
        return
    snapshot, _, _ = project(view, order_key, order)
    old = view.get('patrol_snapshot', order_key)
    if old is not None and all(old.get(k) == v for k, v in snapshot.items()):
        return
    view.put('patrol_snapshot', order_key, snapshot)
    for station in order['stations']:
        if station.get('road'):
            view.edge(f"实测/{station['road_seq']}", f'巡测单/{order_key}', '巡测回传')
    for row in snapshot['rejected']:
        view.edge(f"实测/{row['seq']}", f'巡测单/{order_key}', '巡测失信')


def apply(view, kind, key, rule, data, version):
    require('/' not in key, '对象标识不能含斜杠')
    if kind == 'patrol':
        require(version == 1, '巡测单须使用新标识')
        zone_id = text(data['zone'])
        zone = view.need('zone', zone_id)
        require(active(zone, view.when) and zone['rule'] == rule, '巡测单不适用该服务区规则版本')
        require(not any(row['rule'] == rule for _, row in view.at('9999').history('patrol', key)),
                '同一巡测单不可改挂规则版本')
        quota = integer(data['quota'], 1, MAX_QUOTA)
        plan_patrol(zone, quota)
        # 巡测单绑定服务区规则本身的标识，而非提交事件采用的规则版本流。
        order = {'zone': zone_id, 'rule': zone['rule'], 'quota': quota, 'stations': []}
        view.put('patrol', key, order)
        refresh(view, key)
        return {'status': '巡测单已开立', **view.get('patrol_snapshot', key)}
    order = view.need('patrol', key)
    zone = view.need('zone', order['zone'])
    require(zone['rule'] == rule, '巡测单规则版本不符')
    if kind == 'patrol_dispatch':
        require(not any(station['status'] == '已派出待回传' for station in order['stations']),
                '上一站尚未回传，不能另派新站')
        require(len(order['stations']) < order['quota'], '取样额度已用完')
        require(version == len(order['stations']) * 2 + 2, '巡测单派点版本不连续')
        snapshot, zone, analysis = project(view, key, order)
        require(snapshot['verdict'] == '待查', '明暗补全已全部同调，无须继续派点')
        selected = analysis['selected']
        require(selected is not None, '已无可派坐标')
        point_key = selected['point']
        cell_name, xy = analysis['points'][point_key]
        station = {'seq': len(order['stations']) + 1, 'status': '已派出待回传',
                   'cell': cell_name, 'xy': list(xy), 'point': point_key,
                   'dispatched_at': view.when, 'dispatch_seq': view.seq,
                   'scores': selected['scores'], 'branches': snapshot['analysis']['selected']['branches']}
        order['stations'].append(station)
        view.put('patrol', key, order)
        refresh(view, key)
        return {'status': '巡测站已派出', 'station': station,
                'analysis': view.get('patrol_snapshot', key)['analysis']}
    # patrol_return：一次额度对应一笔实际回传，走原道路实测的校准与现场组合核对。
    station = next((row for row in order['stations'] if row['status'] == '已派出待回传'), None)
    require(station is not None, '没有待回传的巡测站')
    require(version == station['seq'] * 2 + 1, '巡测回传版本不连续')
    cell_name, xy = station['cell'], tuple(station['xy'])
    readings = data['readings']
    require(isinstance(readings, list) and len(readings) == 1
            and tuple(point(readings[0]['xy'])) == xy, '回传必须引用本单当前派出的网格和坐标')
    cell = zone['cells'][cell_name]
    evidence = survey.measurement(view, data, cell['samples'])
    road_key = text(data['road'])
    require(view.at('9999').get('road', road_key) is None, '道路实测标识已占用')
    view.put('road', road_key, evidence | {'zone': order['zone'], 'cell': cell_name,
                                           'rule': zone['rule'], 'patrol': key})
    view.edge(f"校准/{evidence['calibration']}", f'实测/{view.seq}', '授信')
    station.update({'status': '已回传', 'road': road_key, 'road_seq': view.seq,
                    'returned_at': view.when, 'value': readings[0]['value']})
    view.put('patrol', key, order)
    refresh(view, key)
    snapshot = view.get('patrol_snapshot', key)
    return {'status': '巡测回传已归档', 'station': station, 'verdict': snapshot['verdict'],
            'order_status': snapshot['status'], 'quota_used': snapshot['quota_used']}
