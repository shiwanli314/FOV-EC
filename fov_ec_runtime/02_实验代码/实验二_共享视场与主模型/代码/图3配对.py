"""Compare three existing replays on the same complete tracks and fields in Fig. 3.

Field length here is the maximum observed prefix among complete tracks in one
field. It is not a measured recording time or the cost of the 275-field replay.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'公共文件'))
from 项目路径 import P, ROOT, REPORT

RESULT = P / '结果'
FIELDS = RESULT / '图3_共同视场配对.csv'
SUMMARY = RESULT / '图3_配对汇总.csv'


def paired():
    """Return field maxima and method summaries without writing files."""
    offline = pd.read_csv(ROOT / '03_实验结果/明细/offline/逐轨评分.csv.gz',
                          dtype={'视频': str}).rename(columns={'源行': 'row'})
    replay = pd.read_csv(REPORT / '原序逐轨.csv.gz', dtype={'ID2': str})
    scores = pd.read_csv(RESULT / '正式入口逐轨分数.csv.gz')
    ledger = pd.read_csv(RESULT / '正式入口逐场复核.csv', dtype={'video': str})

    # Reconcile the full sequential replay before restricting the evaluation cohort.
    replay = replay.merge(scores[['row', 'Proposed']], on='row', how='outer',
                          validate='one_to_one')
    assert len(replay) == 20121 and replay[['sensitivity', 'Proposed']].notna().all().all()
    np.testing.assert_allclose(replay.sensitivity, replay.Proposed, rtol=0, atol=2e-6)
    sizes = replay.groupby(['ID1', 'ID2']).size()
    assert len(ledger) == len(sizes) == 275 and not ledger.duplicated(['boar', 'video']).any()
    np.testing.assert_array_equal(ledger.set_index(['boar', 'video']).n.loc[sizes.index], sizes)

    complete = replay.loc[replay.main]
    tracks = offline.merge(complete, on='row', validate='one_to_one')
    assert len(tracks) == len(offline) == len(complete) == 6054
    np.testing.assert_array_equal(tracks.猪, tracks.ID1)
    np.testing.assert_array_equal(tracks.视频, tracks.ID2)
    np.testing.assert_array_equal(tracks.规则阳性, tracks.y)
    np.testing.assert_array_equal(tracks.new_seen, tracks.new_stop)
    assert tracks.length.eq(119).all() and not tracks.new_lost.any()
    assert tracks.fixed61_停止点.eq(61).all() and tracks.y.sum() == 898
    assert tracks.groupby('猪').PathFlat_停止点.mean().eq(61).all()

    fields = tracks.groupby(['猪', '视频'], sort=False).agg(
        n=('row', 'size'), Fixed61=('fixed61_停止点', 'max'),
        PathFlat=('PathFlat_停止点', 'max'), Proposed=('new_seen', 'max')
    ).rename_axis(['boar', 'video'])
    assert len(fields) == 270 and fields.n.sum() == len(tracks)
    np.testing.assert_array_equal(fields.Proposed,
                                  ledger.set_index(['boar', 'video']).field.loc[fields.index])

    # Average lengths across tracks or fields; AP across boars with equal weights.
    groups = tracks.groupby('猪')
    assert groups.ngroups == 5
    rows = []
    for name, column, length, score in [
        ('Fixed 61', 'Fixed61', 'fixed61_停止点', 'fixed61_分数'),
        ('PathFlat', 'PathFlat', 'PathFlat_停止点', 'PathFlat_分数'),
        ('Proposed', 'Proposed', 'new_seen', 'Proposed'),
    ]:
        ap = np.mean([average_precision_score(g.y, g[score]) for _, g in groups])
        rows.append(dict(method=name, tracks=len(tracks), fields=len(fields),
                         mean_track=tracks[length].mean(), mean_field=fields[column].mean(), AP=ap))
    return fields.reset_index(), pd.DataFrame(rows)


def check():
    """Verify the saved figure inputs against all four source files."""
    for target, expected in zip((FIELDS, SUMMARY), paired()):
        pd.testing.assert_frame_equal(pd.read_csv(target), expected, rtol=0, atol=1e-12)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if sys.argv[1:] == ['--check']:
        check()
        print('Verified Fig. 3 paired field maxima and AP.')
    elif len(sys.argv) == 1:
        fields, summary = paired()
        fields.to_csv(FIELDS, index=False, encoding='utf-8-sig')
        summary.to_csv(SUMMARY, index=False, encoding='utf-8-sig', float_format='%.16g')
        print(summary.to_string(index=False))
        d = fields.Proposed - fields.PathFlat
        print('Proposed vs PathFlat, shorter / equal / longer:',
              (d < 0).sum(), (d == 0).sum(), (d > 0).sum())
    else:
        raise ValueError('Only --check is supported')
