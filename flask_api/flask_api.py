# Dashboard built on the SB Admin 2 theme: https://startbootstrap.com/themes/sb-admin-2/
import math
import os

from flask import Flask, render_template, request
from pymongo import MongoClient

import dashboard

# MongoDB connection: override with MONGO_URI / MONGO_DB / MONGO_COLLECTION if needed
client = MongoClient(os.environ.get('MONGO_URI', 'mongodb://localhost:27017'))
collection = client[os.environ.get('MONGO_DB', 'indeed2')][os.environ.get('MONGO_COLLECTION', 'indeed6')]

# Number of job ads shown per page on /mongodb
ADS_PER_PAGE = 100
AD_FIELDS = {'query_ville': 1, 'titre': 1, 'nom_de_la_boite': 1, 'adresse': 1,
             'contrat': 1, 'date': 1, 'salaire': 1}

app = Flask(__name__)


@app.route('/')
def homepage():
    filtres = {'poste': request.args.get('poste', ''),
               'ville': request.args.get('ville', ''),
               'contrat': request.args.get('contrat', '')}
    return render_template('index.html', stats=dashboard.tableau_de_bord(**filtres),
                           resultats=dashboard.resultats(), filtres=filtres,
                           postes=dashboard.POSTE_LIBELLES, villes=dashboard.VILLES, contrats=dashboard.CONTRATS,
                           active='dashboard')


@app.route('/mongodb')
def datatest():
    # Paginated: loading all ~19,000 ads into one page was too slow and too heavy
    total = collection.count_documents({})
    pages = max(1, math.ceil(total / ADS_PER_PAGE))
    page = min(max(request.args.get('page', 1, type=int), 1), pages)
    ads = list(collection.find({}, AD_FIELDS)
               .sort('_id', 1)
               .skip((page - 1) * ADS_PER_PAGE)
               .limit(ADS_PER_PAGE))
    return render_template('tables-test.html', questions=ads, len=len(ads),
                           page=page, pages=pages, total=total, active='annonces')


@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404


@app.route('/test')
def anime():
    return render_template('utilities-animation.html')


if __name__ == "__main__":
    # Debug mode (and its interactive debugger) only when explicitly asked for, and local-only by default:
    # the Werkzeug debugger lets anyone who can reach it run code on this machine.
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1',
            host=os.environ.get('FLASK_HOST', '127.0.0.1'),
            port=int(os.environ.get('FLASK_PORT', 8080)))
