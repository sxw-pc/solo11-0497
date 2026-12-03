import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from roadlight import audit, dark_patrol, report
from roadlight.__main__ import consume, load
from roadlight.model import InputError
from roadlight.store import open_store, submit

FIXTURES = Path(__file__).resolve().parent.parent / 'roadlight' / 'fixtures'


def at(clock):
    return f'2026-01-02T{clock}:00+08:00'


def event(kind, key, eid, clock, rule, data, version):
    return {'type': kind, 'object_id': key, 'event_id': eid, 'at': at(clock),
            'expected_version': version, 'rule_version': rule, 'data': data}


def base_events(matrix=None, cells=None, quota_zone=True):
    """甲(0,0)禁暗且不与乙丙相邻；乙(1,0)、丙(2,0)相邻且允许暗区，连片上限一格。"""
    matrix = matrix or {
        '3,0,0,北,开放': 20, '3,1,0,北,开放': 0, '3,2,0,北,开放': 0,
        '4,0,0,北,开放': 0, '4,1,0,北,开放': 16, '4,2,0,北,开放': 10,
    }
    cells = cells or {
        '甲': {'xy': [0, 0], 'kind': '路段', 'samples': [[0, 0]], 'forbid_dark': True},
        '乙': {'xy': [1, 0], 'kind': '路段', 'samples': [[1, 0]], 'allow_dark': True},
        '丙': {'xy': [2, 0], 'kind': '路段', 'samples': [[2, 0]], 'allow_dark': True},
    }
    zone = {'start': at('20:00'), 'end': at('23:59'), 'minimum': 8, 'uniformity': 650,
            'junction_min': 8, 'dark_threshold': 4, 'dark_area': 1, 'cells': cells}
    return [
        event('matrix', 'M', 'm1', '20:00', '网络-1', {'cells': matrix}, 0),
        event('lamp', 'A', 'l1', '20:00', '网络-1',
              {'generation': 1, 'matrix': 'M', 'xy': [0, 0], 'height': 3, 'direction': '北',
               'shield': '开放', 'levels': [500, 1000]}, 0),
        event('lamp', 'B', 'l2', '20:00', '网络-1',
              {'generation': 1, 'matrix': 'M', 'xy': [0, 0], 'height': 4, 'direction': '北',
               'shield': '开放', 'levels': [500, 1000]}, 0),
        event('run', 'A', 'r1', '20:00', '网络-1',
              {'config': 'A@1', 'generation': 1, 'level': 1000}, 0),
        event('run', 'B', 'r2', '20:00', '网络-1',
              {'config': 'B@1', 'generation': 1, 'level': 1000}, 0),
        event('zone', 'Z', 'z1', '20:00', '道路-1', zone, 0),
        event('calibration', '甲-1', 'c1', '20:00', '道路-1',
              {'start': at('20:00'), 'end': at('23:59'), 'instrument': '表甲'}, 0),
    ]


COMB_A = [['A', 'A@1', 1000]]
COMB_B = [['B', 'B@1', 1000]]
# 两采样点格专用：乙格两点都只受 B 影响，保证单灯组合对整格成立。
TWO_SAMPLE_MATRIX = {
    '3,0,0,北,开放': 20, '3,1,0,北,开放': 0, '3,1,1,北,开放': 0, '3,2,0,北,开放': 0,
    '4,0,0,北,开放': 0, '4,1,0,北,开放': 16, '4,1,1,北,开放': 12, '4,2,0,北,开放': 10,
}


class DarkPatrolTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='roadlight-patrol-')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'patrol.sqlite'
        self.seq = 0

    def submit(self, payload):
        with open_store(self.path) as db:
            return submit(db, payload)

    def build(self, extra=()):
        with open_store(self.path) as db:
            rows = [submit(db, item) for item in base_events()]
            rows.extend(submit(db, item) for item in extra)
        return rows

    def patrol(self, quota=2, clock='20:31', key='P', eid='p-open', version=0):
        return self.submit(event('patrol', key, eid, clock, '道路-1', {'zone': 'Z', 'quota': quota}, version))

    def dispatch(self, clock, version, key='P', eid=None):
        eid = eid or f'p-dispatch-{clock}-{version}'
        return self.submit(event('patrol_dispatch', key, eid, clock, '道路-1', {}, version))

    def returned(self, clock, version, cell, xy, value, road, combination, key='P', eid=None):
        eid = eid or f'p-return-{clock}-{road}'
        return self.submit(event('patrol_return', key, eid, clock, '道路-1',
                                 {'road': road, 'calibration': '甲-1', 'combination': combination,
                                  'readings': [{'xy': xy, 'value': value}]}, version))

    def snapshot(self, key='P'):
        with open_store(self.path) as db:
            return report.status(db)['patrols'][key]

    def test_policy_prefers_forbidden_cell_and_records_both_branches(self):
        self.build()
        opened = self.patrol(2)
        self.assertEqual(opened['verdict'], '待查')
        self.assertEqual(opened['status'], '待查可派点')
        self.assertEqual(opened['analysis']['policy'], dark_patrol.POLICY)
        receipt = self.dispatch('21:05', 1)
        station = receipt['station']
        self.assertEqual(station['cell'], '甲')
        self.assertEqual(station['xy'], [0, 0])
        branches = receipt['analysis']['selected']['branches']
        # 甲暗一趟即可证明禁暗格违规；甲亮后该站结束时仍不能判定连片。
        self.assertEqual(branches['dark']['decidable'], 'forbid')
        self.assertIsNone(branches['bright']['decidable'])
        # 整棵安排：禁暗优先让甲在与乙的平局中靠稳定顺序胜出，各候选的两类得分都可解释。
        options = {row['point']: row for row in opened['analysis']['options']}
        self.assertEqual(options['甲/0,0']['scores'], {'forbid': 1, 'area': 0, 'clear': 0})
        self.assertEqual(options['乙/1,0']['scores'], {'forbid': 0, 'area': 0, 'clear': 0})
        self.assertEqual(options['丙/2,0']['scores'], {'forbid': 0, 'area': 0, 'clear': 0})

    def test_dark_branch_proves_violation_in_one_station(self):
        self.build()
        self.patrol(2)
        self.dispatch('21:05', 1)
        receipt = self.returned('21:06', 2, '甲', [0, 0], 2, 'R-甲', COMB_A)
        self.assertEqual(receipt['verdict'], '超限')
        self.assertEqual(receipt['order_status'], '已出具暗区处置依据')
        snap = self.snapshot()
        self.assertTrue(snap['cells']['甲']['fixed_dark'])
        self.assertEqual(snap['completion_counts'], {'forbid': 4, 'area': 0, 'clear': 0, 'total': 4})
        with self.assertRaises(InputError):
            self.dispatch('21:07', 3)
        # 同一回传重交只消费一次额度，且不新增实测。
        again = self.submit(event('patrol_return', 'P', 'p-return-21:06-R-甲', '21:06', '道路-1',
                                  {'road': 'R-甲', 'calibration': '甲-1', 'combination': COMB_A,
                                   'readings': [{'xy': [0, 0], 'value': 2}]}, 2))
        self.assertEqual(again['quota_used'], 1)
        with open_store(self.path) as db:
            self.assertEqual(len(report.status(db)['road_evidence']), 1)

    def test_bright_then_dark_neighbor_stays_pending_after_quota(self):
        self.build()
        self.patrol(2)
        self.dispatch('21:05', 1)
        self.returned('21:06', 2, '甲', [0, 0], 9, 'R-甲', COMB_A)
        second = self.dispatch('21:07', 3)
        self.assertEqual(second['station']['cell'], '乙')
        receipt = self.returned('21:08', 4, '乙', [1, 0], 2, 'R-乙', COMB_B)
        # 甲亮、乙暗、丙未知：乙丙连片与否两种补全并存，额度用完仍待查。
        self.assertEqual(receipt['verdict'], '待查')
        self.assertEqual(receipt['order_status'], '待查')
        with self.assertRaisesRegex(InputError, '取样额度已用完'):
            self.dispatch('21:09', 5)
        snap = self.snapshot()
        self.assertEqual(snap['quota_used'], 2)
        self.assertTrue(snap['cells']['乙']['fixed_dark'])
        self.assertEqual(snap['cells']['丙']['unknown_points'], ['丙/2,0'])

    def test_all_bright_completions_exclude_violation(self):
        self.build()
        self.patrol(2)
        self.dispatch('21:05', 1)
        self.returned('21:06', 2, '甲', [0, 0], 9, 'R-甲', COMB_A)
        self.dispatch('21:07', 3)
        receipt = self.returned('21:08', 4, '乙', [1, 0], 9, 'R-乙', COMB_B)
        # 甲乙均亮，丙单独暗只构成一格允许暗区，所有补全都不超限。
        self.assertEqual(receipt['verdict'], '不超限')
        self.assertEqual(receipt['order_status'], '已排除暗区超限')

    def test_dark_and_missing_points_in_same_cell_keep_cell_dark(self):
        # 乙格两个采样点：一个已见暗点、另一个缺测，仍按原规则认定乙已是暗格。
        cells = {
            '甲': {'xy': [0, 0], 'kind': '路段', 'samples': [[0, 0]], 'forbid_dark': True},
            '乙': {'xy': [1, 0], 'kind': '路段', 'samples': [[1, 0], [1, 1]], 'allow_dark': True},
            '丙': {'xy': [2, 0], 'kind': '路段', 'samples': [[2, 0]], 'allow_dark': True},
        }
        with open_store(self.path) as db:
            for item in base_events(matrix=TWO_SAMPLE_MATRIX, cells=cells):
                submit(db, item)
        opened = self.patrol(2)
        self.assertLessEqual(len(opened['point_order']), dark_patrol.MAX_POINTS)
        self.assertEqual(opened['point_order'], ['甲/0,0', '乙/1,0', '乙/1,1', '丙/2,0'])
        # 先以普通实测给乙格一个暗读数（另一点缺测），不占巡测额度。
        self.submit(event('measure', '乙暗点', 'm-dark', '20:33', '道路-1',
                          {'zone': 'Z', 'cell': '乙', 'calibration': '甲-1', 'combination': COMB_B,
                           'readings': [{'xy': [1, 0], 'value': 1}]}, 0))
        snap = self.snapshot()
        self.assertTrue(snap['cells']['乙']['fixed_dark'])
        self.assertEqual(snap['cells']['乙']['unknown_points'], ['乙/1,1'])
        # 乙暗而丙未知：乙丙连片（面积违规）或丙亮（乙单格合规）两种补全并存，
        # 甲与乙第二点的明暗各带来其余相容补全。
        self.assertEqual(snap['verdict'], '待查')
        kinds = {item['kind'] for item in snap['completions']}
        # 乙已是暗格：含甲暗的补全构成禁暗违规，乙丙连片补全构成面积违规，其余合规。
        self.assertEqual(kinds, {'forbid', 'area', 'clear'})
        self.assertTrue(any(item['dark_cells'] == ['乙'] for item in snap['completions']))
        self.assertTrue(any(set(item['dark_cells']) == {'乙', '丙'} for item in snap['completions']))

    def test_plain_measure_cannot_complete_dispatched_station(self):
        self.build()
        self.patrol(2)
        self.dispatch('21:05', 1)
        self.submit(event('measure', '乙普通', 'm-plain', '21:06', '道路-1',
                          {'zone': 'Z', 'cell': '乙', 'calibration': '甲-1', 'combination': COMB_B,
                           'readings': [{'xy': [1, 0], 'value': 9}]}, 0))
        snap = self.snapshot()
        self.assertEqual(snap['stations'][0]['status'], '已派出待回传')
        self.assertEqual(snap['quota_used'], 1)
        # 回传必须引用当前派出的网格与坐标。
        with self.assertRaisesRegex(InputError, '回传必须引用'):
            self.returned('21:07', 2, '乙', [1, 0], 9, 'R-错', COMB_B)
        with self.assertRaisesRegex(InputError, '上一站尚未回传'):
            self.dispatch('21:08', 2, eid='p-dispatch-blocked')

    def test_late_run_withdraws_basis_but_keeps_other_reading_and_history(self):
        self.build()
        self.patrol(2)
        self.dispatch('21:05', 1)
        self.returned('21:06', 2, '甲', [0, 0], 2, 'R-甲', COMB_A)
        with open_store(self.path) as db:
            basis_seq = db.execute('SELECT MAX(seq) FROM events').fetchone()[0]
        # 乙格普通亮读数只受 B 影响，A 改档不波及它。
        self.submit(event('measure', '乙普通', 'm-bright', '20:33', '道路-1',
                          {'zone': 'Z', 'cell': '乙', 'calibration': '甲-1', 'combination': COMB_B,
                           'readings': [{'xy': [1, 0], 'value': 9}]}, 0))
        # 迟到实档落在关键读数之前，使甲读数申报的组合失实。
        self.submit(event('run', 'A', 'r-late', '20:30', '网络-1',
                          {'config': 'A@1', 'generation': 1, 'level': 500}, 1))
        with open_store(self.path) as db:
            new_seq = db.execute('SELECT MAX(seq) FROM events').fetchone()[0]
            current = report.status(db)['patrols']['P']
            old = report.timeline(db, at('21:09'), basis_seq)['patrols']['P']
            same_time = report.timeline(db, at('21:09'), new_seq)['patrols']['P']
        self.assertEqual(old['verdict'], '超限')
        self.assertEqual(same_time['verdict'], '待查')
        self.assertEqual(current['verdict'], '待查')
        self.assertEqual(current['quota_used'], 1)
        self.assertEqual([row['id'] for row in current['rejected']], ['R-甲'])
        self.assertTrue(any('现场组合与实际运行不符' in row['reasons'] for row in current['rejected']))
        self.assertIn('R-甲', self.road_ids())
        self.assertTrue(current['stations'])
        with open_store(self.path) as db:
            self.assertTrue(audit.replay(db)['matched'])

    def road_ids(self):
        with open_store(self.path) as db:
            return set(report.status(db)['road_evidence'])

    def test_calibration_withdrawal_rejudges_while_records_remain(self):
        self.build()
        self.patrol(2)
        self.dispatch('21:05', 1)
        self.returned('21:06', 2, '甲', [0, 0], 2, 'R-甲', COMB_A)
        with open_store(self.path) as db:
            basis_seq = db.execute('SELECT MAX(seq) FROM events').fetchone()[0]
        self.submit(event('withdraw', '撤回甲', 'w1', '21:20', '道路-1',
                          {'start': at('21:00'), 'end': at('22:00'),
                           'calibration': '甲-1', 'reason': '夜间仪表复核失准'}, 0))
        with open_store(self.path) as db:
            new_seq = db.execute('SELECT MAX(seq) FROM events').fetchone()[0]
            current = report.status(db)['patrols']['P']
            old = report.timeline(db, at('21:21'), basis_seq)['patrols']['P']
            same_time = report.timeline(db, at('21:21'), new_seq)['patrols']['P']
        self.assertEqual(old['verdict'], '超限')
        self.assertEqual(same_time['verdict'], '待查')
        self.assertEqual(current['verdict'], '待查')
        self.assertTrue(any('校准在该时刻失信' in row['reasons'] for row in current['rejected']))
        self.assertEqual(current['stations'][0]['status'], '已回传')
        with open_store(self.path) as db:
            self.assertIn('R-甲', report.status(db)['road_evidence'])
            self.assertTrue(audit.replay(db)['matched'])

    def test_quota_and_point_limits_and_exempt_cells_participate(self):
        cells = {
            '甲': {'xy': [0, 0], 'kind': '路段', 'samples': [[0, 0]], 'forbid_dark': True},
            '豁': {'xy': [1, 0], 'kind': '人行道', 'samples': [[1, 0]],
                   'exempt': True, 'allow_dark': True},
        }
        with open_store(self.path) as db:
            for item in base_events(cells=cells):
                submit(db, item)
        opened = self.patrol(4)
        self.assertEqual(opened['quota'], 4)
        self.assertEqual(opened['point_order'], ['甲/0,0', '豁/1,0'])
        with self.assertRaises(InputError):
            self.patrol(5, key='P2', eid='p2')
        names = [f'格{index}' for index in range(11)]
        too_many = {name: {'xy': [index, 0], 'kind': '路段',
                           'samples': [[index, 0]], 'allow_dark': True}
                    for index, name in enumerate(names)}
        # 每个高度对每个采样坐标显式给零格，避免缺格在开立前报错。
        big_matrix = {f'3,{index},0,北,开放': 0 for index in range(11)}
        big_matrix.update({f'4,{index},0,北,开放': 0 for index in range(11)})
        big_path = Path(self.temp.name) / 'too-many.sqlite'
        with open_store(big_path) as db:
            for item in base_events(matrix=big_matrix, cells=too_many):
                submit(db, item)
            with self.assertRaisesRegex(InputError, '十个'):
                submit(db, event('patrol', 'P3', 'p3', '20:31', '道路-1',
                                 {'zone': 'Z', 'quota': 2}, 0))
            with self.assertRaisesRegex(InputError, '整数超出允许范围'):
                submit(db, event('patrol', 'P4', 'p4', '20:31', '道路-1',
                                 {'zone': 'Z', 'quota': 5}, 0))

    def test_rule_transition_hides_old_order_but_keeps_records(self):
        events = base_events()
        next(item for item in events if item['type'] == 'zone')['data']['end'] = at('22:00')
        with open_store(self.path) as db:
            for item in events:
                submit(db, item)
        self.patrol(2)
        with open_store(self.path) as db:
            zone = next(item for item in events if item['type'] == 'zone')
            replacement = copy.deepcopy(zone)
            replacement.update(event_id='z2', at=at('22:00'), rule_version='道路-2', expected_version=1)
            replacement['data'].update(start=at('22:00'), end=at('23:59'))
            submit(db, replacement)
            seq = db.execute('SELECT MAX(seq) FROM events').fetchone()[0]
            before = report.timeline(db, at('21:30'), seq)['patrols']
            after = report.timeline(db, at('22:30'), seq)['patrols']
            from roadlight.store import View
            view = View(db, '2026-01-02T14:30:00.000000+00:00', seq)
            retained = (list(view.all('patrol')), list(view.all('patrol_snapshot')))
            matched = audit.replay(db)['matched']
        self.assertEqual(list(before), ['P'])
        self.assertEqual(after, {})
        self.assertEqual(retained, (['P'], ['P']))
        self.assertTrue(matched)

    def test_existing_fixtures_still_import_and_patrol_audit_replays(self):
        with open_store(self.path) as db:
            receipts = consume(db, FIXTURES / 'survey-normal.json')
        self.assertGreater(len(receipts), 5)
        # 在既有道路验收夹具上补开巡测单，台账仍可经原审计入口重放。
        with open_store(self.path) as db:
            submit(db, event('patrol', '夜巡', 'patrol-1', '21:10', '道路-1',
                             {'zone': '路口', 'quota': 2}, 0))
            view = report.status(db)
        self.assertIn('夜巡', view['patrols'])
        with open_store(self.path) as db:
            self.assertTrue(audit.replay(db)['matched'])


if __name__ == '__main__':
    unittest.main()
