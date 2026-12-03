import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from . import complaints, dark_patrol, lighting, survey
from .model import Conflict, InputError, dumps, integer, iso, require, text

GROUPS = {**dict.fromkeys(lighting.EVENTS, '调光'), **dict.fromkeys(survey.EVENTS, '验收'),
          **dict.fromkeys(dark_patrol.EVENTS, '验收'), **dict.fromkeys(complaints.EVENTS, '投诉')}
SHARED = {'matrix', 'lamp', 'run', 'zone', 'window', 'calibration'}
PLAN_EVENTS = {'plan', 'approve', 'dispatch', 'execute'}
CASE_EVENTS = {'claim', 'treatment', 'close'}
PATROL_EVENTS = {'patrol', 'patrol_dispatch', 'patrol_return'}


class View:
    def __init__(self, db, when, seq):
        self.db, self.when, self.seq = db, when, seq

    def at(self, when):
        return View(self.db, when, self.seq)

    def history(self, domain, key=None):
        sql = 'SELECT object_id, effective, seq, payload FROM records WHERE domain=? AND effective<=? AND seq<=?'
        args = [domain, self.when, self.seq]
        if key is not None:
            sql += ' AND object_id=?'
            args.append(key)
        return [(key, json.loads(payload) | {'seq': seq, 'effective': effective})
                for key, effective, seq, payload in self.db.execute(sql + ' ORDER BY effective, seq, object_id', args)]

    def all(self, domain):
        return dict(self.history(domain))

    def get(self, domain, key):
        return dict(self.history(domain, key)).get(key)

    def need(self, domain, key):
        item = self.get(domain, key)
        require(item is not None, f'缺少 {domain} 引用 {key}')
        return item

    def put(self, domain, key, payload):
        payload = {k: v for k, v in payload.items() if k not in ('seq', 'effective')}
        self.db.execute('INSERT INTO records VALUES(?,?,?,?,?)',
                        (domain, key, self.when, self.seq, dumps(payload)))
        return payload | {'seq': self.seq, 'effective': self.when}

    def edge(self, source, target, relation):
        self.db.execute('INSERT OR IGNORE INTO dependencies VALUES(?,?,?,?,?)',
                        (self.seq, self.when, source, target, relation))

    def affected(self, lamp):
        return {target for (target,) in self.db.execute('''
            SELECT DISTINCT d.target FROM dependencies d JOIN records r
            ON r.domain='prediction' AND r.object_id=d.target AND r.seq=d.seq AND r.effective=d.effective
            WHERE d.source=? AND d.relation='配光' AND d.seq<=? AND d.effective<=?
              AND NOT EXISTS (SELECT 1 FROM records newer WHERE newer.domain=r.domain
                AND newer.object_id=r.object_id AND newer.seq<=? AND newer.effective<=?
                AND (newer.effective,newer.seq)>(r.effective,r.seq))
            ''', (lamp, self.seq, self.when, self.seq, self.when))}


@contextmanager
def open_store(path):
    db = sqlite3.connect(path, timeout=15, isolation_level=None)
    try:
        db.execute('PRAGMA foreign_keys=ON')
        version = db.execute('PRAGMA user_version').fetchone()[0]
        require(version in (0, 1), '数据库版本不受支持')
        if version == 0:
            db.executescript((Path(__file__).parent / 'migrations/001.sql').read_text())
        yield db
    finally:
        db.close()


def submit(db, event, *, fail=None):
    try:
        return _submit(db, event, fail)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError(f'事件字段无效：{exc}') from exc


def _submit(db, event, fail):
    kind, key, eid = (text(event[k]) for k in ('type', 'object_id', 'event_id'))
    require(kind in GROUPS, '未知事件类型')
    when, expected = iso(event['at']), integer(event['expected_version'], 0)
    rule, data = text(event['rule_version']), event['data']
    require(isinstance(data, dict), 'data 必须为对象')
    raw = dumps(event)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    stream = ('plan' if kind in PLAN_EVENTS else 'case' if kind in CASE_EVENTS
              else 'patrol' if kind in PATROL_EVENTS else kind)
    db.execute('BEGIN IMMEDIATE')
    try:
        previous = db.execute('SELECT digest,receipt FROM events WHERE event_id=?', (eid,)).fetchone()
        if previous:
            if previous[0] != digest:
                raise Conflict('事件 ID 已绑定其他内容')
            db.commit()
            return json.loads(previous[1])
        version = db.execute('SELECT COALESCE(MAX(version),0) FROM events WHERE kind=? AND object_id=?',
                             (stream, key)).fetchone()[0]
        if version != expected:
            raise Conflict(f'对象版本冲突，当前 {version}，预期 {expected}')
        seq = db.execute('INSERT INTO events(event_id,kind,object_id,effective,version,digest,raw) VALUES(?,?,?,?,?,?,?)',
                         (eid, stream, key, when, version + 1, digest, raw)).lastrowid
        view = View(db, when, seq)
        module = {'调光': lighting, '投诉': complaints}.get(GROUPS[kind],
                  dark_patrol if kind in dark_patrol.EVENTS else survey)
        result = module.apply(view, kind, key, rule, data, version + 1)
        refresh(view, kind, key, result, fail)
        receipt = {'event_id': eid, 'seq': seq, 'version': version + 1, **result}
        db.execute('UPDATE events SET receipt=? WHERE seq=?', (dumps(receipt), seq))
        db.commit()
        return receipt
    except BaseException:
        db.rollback()
        raise


def refresh(view, kind, key, result, fail):
    if kind not in {'matrix', 'lamp', 'run', 'execute', 'zone', 'window', 'measure', 'witness',
                    'withdraw', 'patrol', 'patrol_dispatch', 'patrol_return'}:
        return
    if result.get('accepted') is False:
        return
    # Revisit subsequent evidence and configuration boundaries when facts arrive late.
    boundaries = {view.when}
    start = min(view.when, result.get('revisit', view.when))
    boundaries.update(t for (t,) in view.db.execute('''SELECT DISTINCT effective FROM records
        WHERE effective>? AND seq<? AND domain IN
        ('lamp','run','zone','window','road','witness','case','acceptance','case_review','prediction',
         'closure','patrol','patrol_snapshot')''',
        (start, view.seq)))
    for when in sorted(boundaries):
        point = view.at(when)
        targets = lighting.refresh(point, kind, key, result)
        for zone in point.all('zone'):
            survey.refresh(point, zone)
        for order in point.all('patrol'):
            dark_patrol.refresh(point, order)
        if fail is not None:
            fail('道路裁定后')
        complaints.refresh(point, targets, deviation=kind == 'execute' and result.get('deviation', False))
