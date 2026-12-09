// Ads table (/mongodb): DataTables in French. Sorting and search apply to the page shown (100 ads).
$(document).ready(function () {
  $('#dataTable').DataTable({
    pageLength: 25,
    order: [],
    language: {
      lengthMenu: 'Afficher _MENU_ annonces',
      search: 'Rechercher dans cette page :',
      info: 'Annonces _START_ à _END_ sur _TOTAL_ de cette page',
      infoEmpty: 'Aucune annonce',
      infoFiltered: '(filtrées sur _MAX_)',
      zeroRecords: 'Aucune annonce ne correspond',
      paginate: { first: 'Premier', last: 'Dernier', next: 'Suivant', previous: 'Précédent' }
    }
  });
});
