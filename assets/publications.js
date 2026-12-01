const filter = document.querySelector('.publication-filter');
const search = filter.querySelector('input');
const count = filter.querySelector('output');

function normalize(text) {
  return text.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase();
}

const groups = Array.from(document.querySelectorAll('.publication-group'), section => ({
  section,
  papers: Array.from(section.querySelectorAll('.entry'), row => ({
    row,
    text: normalize(row.textContent + ' ' + row.dataset.authors)
  }))
}));

function updateList() {
  const words = normalize(search.value).trim().split(/\s+/);
  let matches = 0;
  for (const {section, papers} of groups) {
    let groupMatches = 0;
    for (const {row, text} of papers) {
      row.hidden = !words.every(word => text.includes(word));
      if (!row.hidden) groupMatches++;
    }
    section.hidden = groupMatches === 0;
    matches += groupMatches;
  }
  count.textContent = matches === 0 ? 'No matches' : matches + (matches === 1 ? ' paper' : ' papers');
}

filter.hidden = false;
search.addEventListener('input', updateList);
updateList();
