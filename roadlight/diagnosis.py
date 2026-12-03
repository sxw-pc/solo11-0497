from . import lighting, survey
from .model import active, integer, interval, point, require, text

EVENTS = {'trial', 'probe'}
PHASES = ('before', 'after')
PHASE_CN = {'before': '原档', 'after': '降档'}
NORMAL = '照常出光'

# 证据尚缺或已失信 / 有效读数与所有假设都矛盾 / 仍有多个相容灯位 / 唯一可派查灯位
STATUS = {'missing': '证据不足', 'contradict': '全部矛盾', 'ambiguous': '多解并存', 'dispatch': '可派查'}


def _junction_samples(zone):
    samples = []
    for cell in zone['cells'].values():
        if cell['kind'] == '交叉口':
            samples.extend(cell['samples'])
    return samples


def _overrides(dim_lamp, dim_level, phase, dark=None):
    overrides = {}
    if phase == 'after':
        overrides[dim_lamp] = dim_level
    if dark is not None:
        overrides[dark] = 0
    return overrides


def _zone_surface(zone):
    return {tuple(xy) for cell in zone['cells'].values() for xy in cell['samples']}


def _safety(view, zone_id, start, end, dim_lamp, dim_level, suspects):
    """逐失光假设、逐相位、逐窗口边界核对路口必测点；照常出光预测仅作对照。"""
    failures, checks = [], []
    for when in sorted(lighting._boundaries(view, start, end)):
        instant = view.at(when)
        zone = instant.get('zone', zone_id)
        if zone is None or not active(zone, when):
            failures.append({'at': when, 'reason': '试调窗口内缺少适用的服务区规则'})
            continue
        samples = _junction_samples(zone)
        hypotheses = [NORMAL, *suspects]
        for phase in PHASES:
            for hypothesis in hypotheses:
                dark = None if hypothesis == NORMAL else hypothesis
                forecast = lighting.predict(instant, samples,
                                            _overrides(dim_lamp, dim_level, phase, dark))
                for row in forecast['points']:
                    passed = row['total'] is not None and row['total'] >= zone['junction_min']
                    checks.append({'at': when, 'phase': PHASE_CN[phase], 'hypothesis': hypothesis,
                                   'xy': row['xy'], 'total': row['total'],
                                   'minimum': zone['junction_min'], 'passed': passed})
                    if not passed:
                        if hypothesis == NORMAL:
                            reason = '缺少配光格或实际档' if row['total'] is None else '照常出光预测低于路口下限'
                        else:
                            reason = '缺少配光格或实际档' if row['total'] is None else '失光假设下路口欠照'
                        failures.append({'at': when, 'phase': PHASE_CN[phase], 'hypothesis': hypothesis,
                                         'xy': row['xy'], 'total': row['total'],
                                         'minimum': zone['junction_min'], 'reason': reason})
    return checks, failures


def _signature(instant, arrangement, dim_lamp, dim_level, dark):
    values = []
    for slot in arrangement['samples']:
        forecast = lighting.predict(instant, [slot['xy']],
                                    _overrides(dim_lamp, dim_level, slot['phase'], dark))
        total = forecast['points'][0]['total']
        if total is None:
            return None
        values.append(total)
    return values[0] - values[1]


def _analyze_arrangements(view, start, end, arrangement_inputs, dim_lamp, dim_level, suspects):
    boundaries = sorted(lighting._boundaries(view, start, end))
    analyses = []
    for index, arrangement in enumerate(arrangement_inputs):
        signatures, feasible, reason = {dark: [] for dark in suspects}, True, None
        for when in boundaries:
            instant = view.at(when)
            for dark in suspects:
                signature = _signature(instant, arrangement, dim_lamp, dim_level, dark)
                if signature is None:
                    feasible, reason = False, '配光格或实际档未知，无法推导区分能力'
                    break
                signatures[dark].append(signature)
            if not feasible:
                break
        if feasible:
            collapsed = {dark: values[0] for dark, values in signatures.items()}
            if any(len(set(values)) != 1 for values in signatures.values()):
                feasible, reason = False, '区分能力在试调窗口内随运行或规则边界变化，无法稳定排试'
            else:
                signatures = collapsed
        if not feasible:
            analyses.append({'id': arrangement['id'], 'index': index, 'samples': arrangement['samples'],
                             'feasible': False, 'reason': reason, 'identifiable': [], 'confusions': []})
            continue
        groups = {}
        for dark, signature in signatures.items():
            groups.setdefault(signature, []).append(dark)
        confusions = [sorted(members) for members in groups.values() if len(members) > 1]
        identifiable = [members[0] for members in groups.values() if len(members) == 1]
        analyses.append({'id': arrangement['id'], 'index': index, 'samples': arrangement['samples'],
                         'feasible': True, 'signatures': signatures,
                         'identifiable': sorted(identifiable), 'confusions': sorted(confusions)})
    return analyses


def _select(analyses, dim_lamp):
    feasible = [item for item in analyses if item['feasible']]
    if not feasible:
        return None, '没有可执行的取样安排'
    choice = max(feasible, key=lambda item: (len(item['identifiable']),
                                             dim_lamp in item['identifiable'], -item['index']))
    rivals = [item for item in feasible if item is not choice and
              len(item['identifiable']) == len(choice['identifiable'])]
    if rivals and dim_lamp in choice['identifiable'] and all(
            dim_lamp not in item['identifiable'] for item in rivals):
        reason = f"各安排可唯一定位的灯位数相同，优先保住被调灯位 {dim_lamp} 的定位机会"
    elif rivals:
        reason = '各安排区分能力相当，按申请顺序保留最先提出的安排'
    else:
        reason = '选中可唯一定位灯位最多的取样安排'
    return choice, reason


def _parse_arrangements(data, surface):
    arrangements = data['arrangements']
    require(isinstance(arrangements, list) and arrangements, '至少提供一套两次取样安排')
    parsed, ids = [], set()
    for arrangement in arrangements:
        aid = text(arrangement['id'])
        require(aid not in ids, '取样安排标识重复')
        ids.add(aid)
        samples = arrangement['samples']
        require(isinstance(samples, list) and len(samples) == 2, '每套安排须恰好两次取样')
        normalized = []
        for slot in samples:
            phase = text(slot['phase'])
            require(phase in PHASES, '取样相位须为 before 或 after')
            xy = point(slot['xy'])
            require(tuple(xy) in surface, '取样点不在服务区规则覆盖的采样点内')
            normalized.append({'phase': phase, 'xy': xy})
        require(len({(slot['phase'], tuple(slot['xy'])) for slot in normalized}) == 2,
                '两次取样的相位与点位组合不能完全相同')
        parsed.append({'id': aid, 'samples': normalized})
    return parsed


def _trial(view, key, rule, data, version):
    require(version == 1, '试调申请须使用新标识')
    start, end = interval(data)
    require(view.when <= start, '试调申请不能追溯草拟')
    zone_id = text(data['zone'])
    start_view = view.at(start)
    zone = start_view.need('zone', zone_id)
    require(active(zone, start) and zone['rule'] == rule, '试调申请不适用该服务区规则')
    dim_data = data['dim']
    dim_lamp = text(dim_data['lamp'])
    dim_lamp_row = start_view.need('lamp', dim_lamp)
    dim_level = integer(dim_data['level'], 0, 1000)
    require(dim_level in dim_lamp_row['levels'], '降档目标不在灯具可用离散档内')
    suspects = data['suspects']
    require(isinstance(suspects, list) and suspects, '至少给出一盏可疑灯')
    suspect_names, names = [], set()
    for name in suspects:
        name = text(name)
        require(name not in names, '可疑灯位重复')
        names.add(name)
        start_view.need('lamp', name)
        suspect_names.append(name)
    require(dim_lamp in names, '被调灯位必须列入可疑灯位')
    baseline_run = lighting.actual(start_view, dim_lamp, dim_lamp_row)
    require(baseline_run is not None, '被调灯位缺少窗口起点的实际档位回执')
    require(dim_level < baseline_run['level'], '试调只允许一次降档')
    arrangements = _parse_arrangements(data, _zone_surface(zone))
    baseline_levels = {}
    for name, lamp in start_view.all('lamp').items():
        run = lighting.actual(start_view, name, lamp)
        if run is not None:
            baseline_levels[name] = run['level']
    checks, safety_failures = _safety(view, zone_id, start, end, dim_lamp, dim_level, suspect_names)
    analyses = _analyze_arrangements(view, start, end, arrangements, dim_lamp, dim_level, suspect_names)
    choice, selection_reason = _select(analyses, dim_lamp)
    failures = list(safety_failures)
    if choice is None:
        failures.append({'reason': selection_reason})
    permitted = not failures
    payload = {'status': '准许' if permitted else '拒发', 'rule': rule, 'zone': zone_id,
               'start': start, 'end': end, 'dim': {'lamp': dim_lamp, 'level': dim_level},
               'suspects': suspect_names, 'baseline_levels': baseline_levels,
               'arrangements': analyses, 'safety_checks': checks, 'failures': failures,
               'selected': choice['id'] if choice else None,
               'selection_reason': selection_reason if choice else None}
    view.put('trial', key, payload)
    view.edge(f'规则/zone/{zone_id}/{zone["seq"]}', f'试调/{key}', '试调规则依据')
    if not permitted:
        return {'accepted': False, 'status': '拒发', 'reason': '试调安全或排试能力不满足要求',
                'failures': failures, 'arrangements': analyses}
    view.edge(dim_lamp, f'试调/{key}', '试调灯位')
    return {'accepted': True, 'status': '准许', 'trial': key,
            'selected': choice, 'selection_reason': selection_reason,
            'arrangements': analyses, 'safety_checks': checks}


def _probe(view, key, rule, data, version):
    trial_id = text(data['trial'])
    trial = view.need('trial', trial_id)
    require(trial['status'] == '准许', '试调申请未获准许，不能受理试测')
    require(trial['rule'] == rule, '试测规则版本与试调许可不符')
    require(active(trial, view.when), '试测采样时刻不在试调窗口内')
    slot_index = integer(data['slot'], 0, 1)
    selected = next(item for item in trial['arrangements'] if item['id'] == trial['selected'])
    require(len(selected['samples']) == 2 and slot_index < len(selected['samples']), '取样槽位无效')
    slot = selected['samples'][slot_index]
    previous = view.at('9999').get('probe', key)
    require(previous is None or (previous['trial'] == trial_id and previous['effective'] == view.when),
            '试测更正须保留原试调与采样时刻')
    for other in view.all('probe').values():
        if other['trial'] == trial_id and other['slot'] == slot_index and other['seq'] != view.seq:
            require(other.get('object') == key, '该取样槽位已有试测，两次读数已满')
    xy = point(data['xy'])
    require(xy == slot['xy'], '采样点与获准安排不符')
    historical = view.at(view.when)
    dim_lamp, dim_level = trial['dim']['lamp'], trial['dim']['level']
    lamp = historical.need('lamp', dim_lamp)
    run = lighting.actual(historical, dim_lamp, lamp)
    expected = dim_level if slot['phase'] == 'after' else trial['baseline_levels'][dim_lamp]
    require(run is not None and run['level'] == expected, '试测时刻实际档位与获准相位不符')
    calibration = text(data['calibration'])
    combination = data['combination']
    value = integer(data['value'], 0)
    measurement = survey.measurement(
        view, {'calibration': calibration, 'combination': combination,
               'readings': [{'xy': xy, 'value': value}]}, [xy])
    evidence = measurement | {'effective': view.when, 'calibration': calibration,
                              'combination': measurement['combination']}
    reasons, _ = survey.trust(view, evidence, [xy])
    require(not reasons, '；'.join(reasons))
    for other in view.all('probe').values():
        if other['trial'] == trial_id and other['slot'] != slot_index:
            require(other['calibration'] == calibration, '同一轮两次读数须使用同一台仪表校准')
    view.put('probe', key, {'trial': trial_id, 'slot': slot_index, 'phase': slot['phase'],
                            'xy': xy, 'value': value, 'calibration': calibration, 'rule': rule,
                            'combination': measurement['combination'],
                            'observed_combination': measurement['observed_combination'],
                            'observed_receipts': measurement['observed_receipts']})
    view.edge(f'校准/{calibration}', f'试测/{view.seq}', '授信')
    return {'status': '试测已归档', 'trial': trial_id, 'slot': slot_index}


def apply(view, kind, key, rule, data, version):
    require('/' not in key, '对象标识不能含斜杠')
    require(isinstance(data, dict), 'data 必须为对象')
    if kind == 'trial':
        return _trial(view, key, rule, data, version)
    return _probe(view, key, rule, data, version)


def _slot_evaluation(view, trial, slot_index, slot, probe):
    if probe is None:
        return {'slot': slot_index, 'phase': slot['phase'], 'xy': slot['xy'],
                'valid': False, 'reasons': ['试测缺证']}
    reasons = []
    if probe['xy'] != slot['xy']:
        reasons.append('采样点与获准安排不符')
    historical = view.at(probe['effective'])
    dim_lamp, dim_level = trial['dim']['lamp'], trial['dim']['level']
    lamp = historical.get('lamp', dim_lamp)
    run = lighting.actual(historical, dim_lamp, lamp) if lamp else None
    expected = dim_level if slot['phase'] == 'after' else trial['baseline_levels'][dim_lamp]
    if run is None:
        reasons.append('试测失去档位依据：采样时刻缺少实际档位回执')
    elif run['level'] != expected:
        reasons.append('试测失去档位依据：实际档位与获准相位不符')
    reasons.extend(survey.trust(historical, probe, [probe['xy']])[0])
    return {'slot': slot_index, 'phase': slot['phase'], 'xy': probe['xy'], 'probe': probe['seq'],
            'at': probe['effective'], 'value': probe['value'], 'calibration': probe['calibration'],
            'valid': not reasons, 'reasons': reasons}


def evaluate(view, trial_id):
    trial = view.need('trial', trial_id)
    selected = next(item for item in trial['arrangements'] if item['id'] == trial['selected'])
    probes = {}
    for probe in view.all('probe').values():
        if probe['trial'] == trial_id:
            probes[probe['slot']] = probe
    slots = [_slot_evaluation(view, trial, index, slot, probes.get(index))
             for index, slot in enumerate(selected['samples'])]
    base = {'trial': trial_id, 'rule': trial['rule'], 'status': STATUS['missing'],
            'dispatch': None, 'compatible': [], 'slots': slots, 'suspects': trial['suspects'],
            'arrangement': trial['selected']}
    if any(not slot['valid'] for slot in slots):
        return base
    compatible = []
    for dark in trial['suspects']:
        offsets = set()
        for slot in slots:
            probe = probes[slot['slot']]
            forecast = lighting.predict(view.at(probe['effective']), [probe['xy']], {dark: 0})
            total = forecast['points'][0]['total']
            if total is None:
                offsets = None
                break
            offsets.add(probe['value'] - total)
        if offsets is not None and len(offsets) == 1:
            compatible.append({'lamp': dark, 'offset': offsets.pop()})
    if not compatible:
        base['status'] = STATUS['contradict']
    elif len(compatible) == 1:
        base['status'] = STATUS['dispatch']
        base['dispatch'] = compatible[0]['lamp']
        base['compatible'] = compatible
    else:
        base['status'] = STATUS['ambiguous']
        base['compatible'] = compatible
    return base


def refresh(view):
    for trial_id, trial in view.all('trial').items():
        if trial['status'] != '准许':
            continue
        payload = evaluate(view, trial_id)
        old = view.get('diagnosis', trial_id)
        if old is not None and all(old.get(k) == v for k, v in payload.items()):
            continue
        view.put('diagnosis', trial_id, payload)
        for slot in payload['slots']:
            if slot.get('probe') is not None:
                view.edge(f"试测/{slot['probe']}", f'诊断/{trial_id}', '诊断裁定')
