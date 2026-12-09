"""Salary figures for the dashboard, computed from the files exported by the ML notebook.

flask_api/data/annonces.csv   one row per job ad: features + yearly salary (min / max)
flask_api/data/resultats.json salary bands and model performance
"""
import json
import os

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
ANNONCES_CSV = os.path.join(DATA_DIR, 'annonces.csv')
RESULTATS_JSON = os.path.join(DATA_DIR, 'resultats.json')

VILLES = {'Nantes': 'Nantes', 'Bordeaux': 'Bordeaux', 'Idf': 'Île-de-France', 'Lyon': 'Lyon', 'Toulouse': 'Toulouse'}
CONTRATS = {'CDI': 'CDI', 'CDD': 'CDD', 'freelance_interim': 'Freelance / intérim',
            'stage_apprentissage': 'Stage / alternance', 'inconnu': 'Non précisé'}
POSTES = ['developpeur', 'business intelligence', 'data scientist', 'data science', 'data analyst',
          'data engineer', 'data architect', 'data protection', 'data manager', 'data concepteur',
          'big data', 'devops', 'web developer', 'full stack developer', 'web architect',
          'front end developer', 'back end developer']
# Libellés affichés (les valeurs ci-dessus sont celles des recherches Indeed, sans accents)
POSTE_LIBELLES = {p: ('Développeur' if p == 'developpeur' else p[0].upper() + p[1:]) for p in POSTES}

_cache = {}


def _load(path, reader):
    """Read a file once, and again only when it changes on disk."""
    if not os.path.exists(path):
        return None
    mtime = os.path.getmtime(path)
    if _cache.get(path, (None,))[0] != mtime:
        _cache[path] = (mtime, reader(path))
    return _cache[path][1]


def annonces():
    return _load(ANNONCES_CSV, lambda p: pd.read_csv(p, dtype={'query_poste': str}))


def resultats():
    return _load(RESULTATS_JSON, lambda p: json.load(open(p, encoding='utf-8')))


def filtrer(df, poste='', ville='', contrat=''):
    if poste:
        df = df[df['query_poste'].fillna('').str.split(', ').apply(lambda postes: poste in postes)]
    if ville in VILLES:
        df = df[df[ville] == 1]
    if contrat in CONTRATS:
        df = df[df[contrat] == 1]
    return df


def _moyennes(df, groupes):
    """Average min / max salary and ad count for each 0/1 column in `groupes`."""
    lignes = []
    for colonne, libelle in groupes.items():
        sel = df[df[colonne] == 1]
        lignes.append({'label': libelle, 'n': int(len(sel)),
                       'min': round(sel['min_salaire'].mean()) if len(sel) else None,
                       'max': round(sel['max_salaire'].mean()) if len(sel) else None})
    return lignes


def tableau_de_bord(poste='', ville='', contrat=''):
    df = annonces()
    if df is None:
        return None
    selection = filtrer(df, poste, ville, contrat)
    avec_salaire = selection[selection['min_salaire'].notna()]

    par_poste = []
    for p in POSTES:
        sel = filtrer(avec_salaire, poste=p)
        if len(sel) >= 10:  # en dessous de 10 salaires, la moyenne n'a pas de sens
            par_poste.append({'label': POSTE_LIBELLES[p], 'n': int(len(sel)), 'min': round(sel['min_salaire'].mean()),
                              'max': round(sel['max_salaire'].mean())})
    par_poste.sort(key=lambda x: x['min'], reverse=True)

    return {
        'nbr_annonces': int(len(selection)),
        'nbr_salaires': int(len(avec_salaire)),
        'part_salaires': round(100 * len(avec_salaire) / len(selection)) if len(selection) else 0,
        'mediane_min': round(avec_salaire['min_salaire'].median()) if len(avec_salaire) else None,
        'mediane_max': round(avec_salaire['max_salaire'].median()) if len(avec_salaire) else None,
        'par_ville': _moyennes(avec_salaire, VILLES),
        'par_contrat': [{'label': lib, 'n': int(selection[col].sum())} for col, lib in CONTRATS.items()],
        'par_poste': par_poste,
    }
