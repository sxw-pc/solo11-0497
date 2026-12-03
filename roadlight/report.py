from . import lighting
from .model import active, iso, require
from .store import View


def timeline(db, when, seq):
    require(type(seq) is int and seq >= 0, '截至序号必须为非负整数')
    view = View(db, iso(when), seq)
    configurations = view.all('lamp')
    known = view.at('9999')
    operation = {}
    for lamp_id, lamp in configurations.items():
        run = lighting.actual(view, lamp_id, lamp)
        if run is None:
            operation[lamp_id] = {'status': '未知', 'configuration': lamp['config']}
            continue
        later = [row['effective'] for _, row in known.history('run', f"{lamp_id}/{lamp['config']}")
                 if row['effective'] > view.when]
        later.extend(row['effective'] for _, row in known.history('lamp', lamp_id) if row['effective'] > view.when)
        operation[lamp_id] = run | {'start': run['effective'], 'end': min(later, default=None)}
    zones = {key: zone for key, zone in view.all('zone').items() if active(zone, view.when)}
    cases, windows = view.all('case'), view.all('window')
    reviews = {}
    for key, row in view.all('case_review').items():
        in_window = active(windows[cases[key]['window']], view.when)
        reviews[key] = row | {'in_window': in_window, 'ready': row['ready'] and in_window}
    return {'at': view.when, 'as_of': seq, 'configurations': configurations, 'operation': operation,
            'zones': zones, 'windows': windows, 'plans': view.all('plan'),
            'predictions': {target: lighting.predict(view, samples) for target, samples in lighting.surfaces(view)},
            'acceptance': {key: row for key, row in view.all('acceptance').items() if key in zones},
            'patrols': {key: row for key, row in view.all('patrol_snapshot').items()
                        if row['zone'] in zones
                        and zones[row['zone']]['rule'] == row['rule']
                        and active(zones[row['zone']], view.when)},
            'road_evidence': view.all('road'), 'window_evidence': view.all('witness'),
            'cases': cases, 'claims': view.all('claim'), 'reviews': reviews,
            'closures': [row | {'case': key} for key, row in view.history('closure')],
            'acceptance_history': [row | {'zone': key} for key, row in view.history('acceptance')],
            'review_history': [row | {'case': key} for key, row in view.history('case_review')],
            'treatments': view.all('treatment'), 'calibrations': view.all('calibration'),
            'withdrawals': known.all('withdrawal'), 'execution': view.all('execution')}


def status(db, when=None):
    seq, latest = db.execute('SELECT COALESCE(MAX(seq),0), MAX(effective) FROM events').fetchone()
    when = when or latest or '1970-01-01T00:00:00+00:00'
    return timeline(db, when, seq)


def history(db, window, lamp, at):
    report = status(db, at)
    return [row for row in report['closures'] if report['cases'][row['case']]['window'] == window
            and any(item[0] == lamp for item in row['combination'])]


def treatment_history(db, window, lamp, at):
    when = iso(at)
    seq = db.execute('SELECT COALESCE(MAX(seq),0) FROM events').fetchone()[0]
    view = View(db, when, seq)
    cases = view.all('case')
    rows = [row | {'case': key} for key, row in view.history('treatment')
            if cases[key]['window'] == window and any(run['lamp'] == lamp for run in row['runs'])
            and row['night'][0] <= when < row['night'][1]]
    closures = [row | {'case': key} for key, row in view.history('closure')
                if cases[key]['window'] == window and row['night'][0] <= when < row['night'][1]
                and any(item[0] == lamp for item in row['combination'])]
    return {'treatments': rows, 'closures': closures}
