// Charts for the salary dashboard. Data comes from the page (window.DASHBOARD, set by Flask).
(function () {
  var data = window.DASHBOARD;
  if (!data || typeof Chart === 'undefined') return;

  Chart.defaults.global.defaultFontFamily = 'Nunito, -apple-system, system-ui, sans-serif';
  Chart.defaults.global.defaultFontColor = '#5a5c69';

  var BLUE = '#4e73df', TEAL = '#36b9cc';
  var euros = function (v) { return Math.round(v).toLocaleString('fr-FR') + ' €'; };

  function salaryOptions(horizontal) {
    var valueAxis = [{ ticks: { beginAtZero: true, callback: euros }, gridLines: { color: '#eaecf4' } }];
    var labelAxis = [{ gridLines: { display: false } }];
    return {
      maintainAspectRatio: false,
      legend: { position: 'bottom' },
      tooltips: {
        callbacks: {
          label: function (item, chart) {
            var row = chart.datasets[item.datasetIndex].rows[item.index];
            var value = horizontal ? item.xLabel : item.yLabel;
            return chart.datasets[item.datasetIndex].label + ' : ' + euros(value) + ' (' + row.n + ' annonces)';
          }
        }
      },
      scales: horizontal ? { xAxes: valueAxis, yAxes: labelAxis } : { xAxes: labelAxis, yAxes: valueAxis }
    };
  }

  function salaryChart(id, rows, horizontal) {
    rows = rows.filter(function (r) { return r.min !== null; });
    new Chart(document.getElementById(id), {
      type: horizontal ? 'horizontalBar' : 'bar',
      data: {
        labels: rows.map(function (r) { return r.label; }),
        datasets: [
          { label: 'Bas de fourchette (moyenne)', backgroundColor: BLUE, rows: rows, data: rows.map(function (r) { return r.min; }) },
          { label: 'Haut de fourchette (moyenne)', backgroundColor: TEAL, rows: rows, data: rows.map(function (r) { return r.max; }) }
        ]
      },
      options: salaryOptions(horizontal)
    });
  }

  salaryChart('chartVilles', data.par_ville, false);
  salaryChart('chartPostes', data.par_poste, true);

  var contrats = data.par_contrat.filter(function (c) { return c.n > 0; });
  new Chart(document.getElementById('chartContrats'), {
    type: 'doughnut',
    data: {
      labels: contrats.map(function (c) { return c.label; }),
      datasets: [{
        data: contrats.map(function (c) { return c.n; }),
        backgroundColor: ['#4e73df', '#1cc88a', '#36b9cc', '#f6c23e', '#858796']
      }]
    },
    options: { maintainAspectRatio: false, cutoutPercentage: 60, legend: { position: 'bottom' } }
  });
})();
