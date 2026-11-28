#!/usr/bin/env python3
"""Compile a local, source-exposure x discourse-order experiment; never run models.

Structural validation is not semantic verification or proof of review authenticity.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path

ARMS = ('visible-original', 'visible-alternative', 'obscured-original', 'obscured-alternative')
GENRES = ('community notice', 'archive report')
SLOTS = ('subject', 'relation', 'object', 'polarity', 'modality', 'attribution', 'conditions')


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def tokens(value):
    return re.findall(r"\w+", value.casefold())


def copied_ngrams(source, representation, n=8):
    """Surface-exposure diagnostic only; legitimate fixed expressions may match."""
    if type(n) is not int or n < 1:
        raise ValueError('n must be a positive integer')
    left, right = tokens(source), tokens(representation)
    source_grams = {tuple(left[i:i+n]) for i in range(len(left)-n+1)}
    return sorted({' '.join(right[i:i+n]) for i in range(len(right)-n+1)
                   if tuple(right[i:i+n]) in source_grams})


def review_digest(row):
    """Bind the declared review to every source/ledger/order/writer-metadata input."""
    keys = ('family_id', 'source', 'source_sha256', 'genre', 'claims',
            'original_order', 'alternative_order', 'precedence')
    return digest(json.dumps({key: row[key] for key in keys}, ensure_ascii=False,
                             sort_keys=True, separators=(',', ':')))


def validate(row):
    if not isinstance(row, dict):
        raise ValueError('row must be an object')
    for key in ('family_id', 'source', 'source_sha256', 'genre'):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f'nonempty {key} required')
    if row['genre'] not in GENRES:
        raise ValueError('genre must be an allowed controlled label')
    if digest(row['source']) != row['source_sha256']:
        raise ValueError('source hash mismatch')
    claims = row.get('claims')
    if not isinstance(claims, list) or not claims:
        raise ValueError('claims required')
    ids = []
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {'id', 'slots', 'source_span', 'source_quote'}:
            raise ValueError('claim fields must be exactly id, slots, source_span, source_quote')
        cid = claim['id']
        if not isinstance(cid, str) or not cid or cid in ids:
            raise ValueError('unique nonempty claim IDs required')
        ids.append(cid)
        slots = claim['slots']
        if not isinstance(slots, dict) or set(slots) != set(SLOTS):
            raise ValueError('all seven semantic slots required, no extra fields')
        if any(not isinstance(v, str) or not v.strip() for v in slots.values()):
            raise ValueError('semantic slots must be explicit nonempty strings')
        if slots['polarity'] not in ('affirmed', 'negated'):
            raise ValueError('polarity must be affirmed or negated')
        span = claim['source_span']
        if not isinstance(span, list) or len(span) != 2 or any(type(x) is not int for x in span):
            raise ValueError('two integer source offsets required')
        a, b = span
        if not 0 <= a < b <= len(row['source']) or row['source'][a:b] != claim['source_quote']:
            raise ValueError('source span mismatch')
    edges = row.get('precedence')
    if not isinstance(edges, list):
        raise ValueError('explicit precedence list required')
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2 or any(x not in ids for x in edge) or edge[0] == edge[1]:
            raise ValueError('invalid precedence edge')
    for key in ('original_order', 'alternative_order'):
        order = row.get(key)
        if not isinstance(order, list) or len(order) != len(ids) or any(not isinstance(x, str) for x in order) or set(order) != set(ids):
            raise ValueError('each order must contain every claim exactly once')
        if any(order.index(a) >= order.index(b) for a, b in edges):
            raise ValueError('order violates precedence')
    if row['original_order'] == row['alternative_order']:
        raise ValueError('alternative order must differ')
    review = row.get('ledger_review')
    if not isinstance(review, dict) or review.get('status') not in ('pending', 'reviewed'):
        raise ValueError('explicit ledger review status required')
    if review['status'] == 'reviewed' and (
            review.get('source_sha256') != row['source_sha256']
            or review.get('ledger_sha256') != review_digest(row)
            or not isinstance(review.get('reviewer'), str) or not review['reviewer'].strip()):
        raise ValueError('review declaration must bind source, ledger, orders and reviewer; declaration is not authentication')
    return row


def writer_payload(row, order):
    # An allow-list: provenance quotes, source offsets, review notes and detector
    # observations must never become accidental writing-model input.
    by_id = {c['id']: c for c in row['claims']}
    return {'genre': row['genre'], 'ordered_facts': [
        {slot: by_id[cid]['slots'][slot] for slot in SLOTS}
        for cid in order]}


def prompt(row, arm):
    validate(row)
    if arm not in ARMS:
        raise ValueError('unknown arm')
    exposure, order_name = arm.split('-')
    payload = writer_payload(row, row[order_name + '_order'])
    instruction = (
        'Write one coherent paragraph from the supplied structured facts in their listed order. '
        'Use natural English suited to the genre, without adding examples, interpretation or conclusions. '
        'Preserve every fact, participant role, quantity, unit, negation, uncertainty, attribution and condition. '
        'Slots describe meaning, not phrases that must be copied. Do not strengthen evidence or imply causation. '
        'Return only the paragraph. If facts conflict or are insufficient, return CANNOT_DRAFT rather than inventing details.\n'
    )
    result = instruction + 'FACTS:\n' + json.dumps(payload, ensure_ascii=False, indent=2)
    if exposure == 'visible':
        result += '\nORIGINAL PROSE (same facts):\n' + row['source']
    return result


def compile_experiment(data):
    if not isinstance(data, dict):
        raise ValueError('fixture must be an object')
    if data.get('schema_version') != 'source-obscured-v1' or data.get('rights_status') != 'invented-for-this-pilot':
        raise ValueError('expected invented source-obscured-v1 fixture')
    rows = data.get('sources')
    if not isinstance(rows, list) or not rows:
        raise ValueError('sources required')
    families = set()
    jobs = []
    for row in rows:
        validate(row)
        if row['family_id'] in families:
            raise ValueError('duplicate family')
        families.add(row['family_id'])
        for arm in ARMS:
            p = prompt(row, arm)
            jobs.append({'family_id': row['family_id'], 'arm': arm,
                         'source_sha256': row['source_sha256'], 'prompt_sha256': digest(p),
                         'prompt': p, 'generation_ready': False, 'authorization': 'not-granted',
                         'ledger_sha256': review_digest(row), 'ledger_review_status': row['ledger_review']['status'],
                         'ledger_source_8gram_matches': copied_ngrams(row['source'], json.dumps(writer_payload(row, row[arm.split('-')[1] + '_order']))),
                         'generation_status': 'not-run', 'target_status': 'not-measured'})
    return {'schema_version': 'source-obscured-prompts-v1', 'status': 'prompts-only-not-validated',
            'warning': 'Slot completeness and prose fidelity require independent source-grounded review. No detector inference.',
            'jobs': jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.fixture.read_text(encoding='utf-8'))
        print(json.dumps(compile_experiment(data), ensure_ascii=False, indent=2))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
