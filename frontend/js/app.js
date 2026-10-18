/**
 * CineML — Front-End Application Logic
 * Integrates with FastAPI backend, MongoDB Atlas preferences,
 * and ML Nearest Neighbors 'You Might Also Like' recommendations.
 */

// Dynamic API Base URL
// When loaded on Render or direct FastAPI server: uses relative paths ('')
// When loaded via local development servers (e.g., Live Server port 5500 or file://):
// tries local port 8000 first, and automatically falls back to deployed Render API!
const RENDER_API_FALLBACK = 'https://cineml-movie-recommender.onrender.com';
let API_BASE = '';

if (
  window.location.protocol === 'file:' || 
  window.location.port === '5500' || 
  window.location.port === '3000' || 
  window.location.port === '5173'
) {
  API_BASE = 'http://127.0.0.1:8000';
}

// Application State
const state = {
  selectedGenres: new Set(['Action', 'Science Fiction']), // Sensible default
  selectedMovieId: null,
  activeSuggestionIndex: -1,
  currentSearchAbortController: null,
  debounceTimer: null,
};

// DOM Cache
const elements = {
  // Navigation & Status
  statusDot: document.getElementById('status-dot'),
  statusText: document.getElementById('status-text'),
  notificationBanner: document.getElementById('notification-banner'),
  notificationMsg: document.getElementById('notification-message'),
  notificationClose: document.getElementById('notification-close'),

  // Preferences Form
  genreChipsContainer: document.getElementById('genre-chips-container'),
  ratingSelect: document.getElementById('rating-select'),
  limitSelect: document.getElementById('limit-select'),
  discoverBtn: document.getElementById('discover-btn'),

  // Title Search Box
  searchInput: document.getElementById('movie-search-input'),
  clearSearchBtn: document.getElementById('clear-search-btn'),
  suggestionsDropdown: document.getElementById('search-suggestions-dropdown'),
  getRecsBtn: document.getElementById('get-recommendations-btn'),

  // Results Section
  resultsHeading: document.getElementById('results-heading'),
  resultsSubtitle: document.getElementById('recommendations-subtitle'),
  resultsBadge: document.getElementById('results-count-badge'),
  resultsCountText: document.getElementById('results-count-text'),
  loadingSpinner: document.getElementById('loading-spinner-container'),
  recsGrid: document.getElementById('recommendations-grid'),
  initialEmptyState: document.getElementById('initial-empty-state'),

  // Movie Details Modal & "You Might Also Like" Bar
  modalOverlay: document.getElementById('movie-detail-modal'),
  modalCloseBtn: document.getElementById('modal-close-btn'),
  modalPoster: document.getElementById('modal-poster'),
  modalTitle: document.getElementById('modal-movie-title'),
  modalRating: document.getElementById('modal-rating'),
  modalYear: document.getElementById('modal-year'),
  modalGenres: document.getElementById('modal-genres'),
  modalOverview: document.getElementById('modal-overview'),
  modalRecsTrack: document.getElementById('modal-recs-track'),
};

// ---------------- Initialization ----------------

document.addEventListener('DOMContentLoaded', async () => {
  await initApiStatus();
  initGenres();
  attachEventListeners();
  // Automatically load initial recommendations based on default genres
  loadPreferenceRecommendations();
});

// ---------------- API Status Checker ----------------

async function initApiStatus() {
  try {
    let res = null;
    let endpoint = API_BASE ? `${API_BASE}/health` : '/health';

    try {
      res = await fetch(endpoint, { method: 'GET' });
      if (!res.ok) {
        res = await fetch(API_BASE ? `${API_BASE}/` : '/', { method: 'GET' });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
      }
    } catch (primaryErr) {
      // If local dev server is offline, auto-connect to live Render backend
      if (API_BASE && API_BASE !== RENDER_API_FALLBACK) {
        console.warn(`Local API at ${API_BASE} not reachable. Auto-connecting to live Render backend at ${RENDER_API_FALLBACK}...`);
        API_BASE = RENDER_API_FALLBACK;
        res = await fetch(`${API_BASE}/health`, { method: 'GET' });
        if (!res.ok) {
          res = await fetch(`${API_BASE}/`, { method: 'GET' });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
        }
      } else {
        throw primaryErr;
      }
    }

    const data = await res.json();

    if (data.status === 'ok') {
      elements.statusDot.className = 'status-indicator ready';
      const count = data.mongodb_movies_count || data.local_movies_count || 0;
      let statusLabel = data.mongodb_connected
        ? `MongoDB Atlas Ready (${Number(count).toLocaleString()} movies)`
        : `Local ML Engine Ready (${Number(count).toLocaleString()} movies)`;

      if (data.tmdb_configured) {
        statusLabel += ' • TMDB Active';
      }
      elements.statusText.textContent = statusLabel;
      hideNotification();
    }
  } catch (err) {
    elements.statusDot.className = 'status-indicator error';
    elements.statusText.textContent = 'Backend Offline';
    showNotification('Backend Offline: Could not reach CineML API. If running locally, start server with: py -m uvicorn api:app --reload', 'error');
  }
}

// ---------------- Initialize Genres from API ----------------

async function initGenres() {
  try {
    const res = await fetch(`${API_BASE}/genres`);
    if (!res.ok) return;
    const data = await res.json();
    if (!data.genres || !data.genres.length) return;

    elements.genreChipsContainer.innerHTML = '';
    data.genres.forEach(genre => {
      const chip = document.createElement('div');
      chip.className = `genre-chip ${state.selectedGenres.has(genre) ? 'active' : ''}`;
      chip.dataset.genre = genre;
      chip.textContent = genre;
      elements.genreChipsContainer.appendChild(chip);
    });
  } catch (e) {
    // Keep fallback static genre chips if offline
  }
}

// ---------------- Event Listeners ----------------

function attachEventListeners() {
  // Toggle genre chips
  elements.genreChipsContainer.addEventListener('click', (e) => {
    const chip = e.target.closest('.genre-chip');
    if (!chip) return;
    const genre = chip.dataset.genre;

    if (state.selectedGenres.has(genre)) {
      state.selectedGenres.delete(genre);
      chip.classList.remove('active');
    } else {
      state.selectedGenres.add(genre);
      chip.classList.add('active');
    }
  });

  // Discover button click - triggers search and scrolls to results
  elements.discoverBtn.addEventListener('click', () => {
    loadPreferenceRecommendations(true);
  });

  // Search button click
  elements.getRecsBtn.addEventListener('click', () => {
    const query = elements.searchInput.value.trim();
    if (query) {
      executeTitleSearch(query);
    }
  });

  // Search input typing
  elements.searchInput.addEventListener('input', handleSearchInput);
  elements.searchInput.addEventListener('keydown', handleSearchKeydown);

  // Clear search
  elements.clearSearchBtn.addEventListener('click', () => {
    elements.searchInput.value = '';
    elements.clearSearchBtn.hidden = true;
    hideSuggestions();
  });

  // Close suggestions when clicking outside
  document.addEventListener('click', (e) => {
    if (!e.target.closest('#search-section')) {
      hideSuggestions();
    }
  });

  // Click on movie in grid to open detail modal
  elements.recsGrid.addEventListener('click', (e) => {
    const card = e.target.closest('.movie-card');
    if (!card || !card.dataset.movieId) return;
    openMovieDetails(Number(card.dataset.movieId));
  });

  // Modal close listeners
  elements.modalCloseBtn.addEventListener('click', closeMovieDetails);
  elements.modalOverlay.addEventListener('click', (e) => {
    if (e.target === elements.modalOverlay) {
      closeMovieDetails();
    }
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && elements.modalOverlay.classList.contains('open')) {
      closeMovieDetails();
    }
  });

  // Notification close
  elements.notificationClose.addEventListener('click', hideNotification);
}

// ---------------- Preference-Based Recommendations ----------------

async function loadPreferenceRecommendations(shouldScroll = false) {
  showLoading(true);
  hideNotification();

  const genres = Array.from(state.selectedGenres);
  const minRating = parseFloat(elements.ratingSelect.value) || 0.0;
  const limit = parseInt(elements.limitSelect.value, 10) || 18;

  try {
    const res = await fetch(`${API_BASE}/recommend/preferences`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        genres: genres,
        min_rating: minRating,
        limit: limit,
      })
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    elements.resultsHeading.textContent = genres.length 
      ? `Movies in ${genres.slice(0, 3).join(', ')}${genres.length > 3 ? '...' : ''}`
      : 'Curated Movies';

    elements.resultsSubtitle.textContent = (data.source === 'mongodb_atlas')
      ? 'Loaded directly from MongoDB Atlas based on your preferences. Click any movie to see details and similar recommendations.'
      : 'Loaded from CineML dataset. Click any movie to see details and similar recommendations.';

    elements.resultsBadge.hidden = false;
    elements.resultsCountText.textContent = `${data.count} movies`;

    renderMoviesGrid(data.movies);

    if (shouldScroll) {
      scrollToResults();
    }
  } catch (err) {
    showNotification(`Could not fetch recommendations: ${err.message}`, 'error');
  } finally {
    showLoading(false);
  }
}


// ---------------- Render Movies Grid ----------------

function renderMoviesGrid(movies) {
  elements.recsGrid.innerHTML = '';

  if (!movies || movies.length === 0) {
    elements.recsGrid.innerHTML = `
      <div class="empty-state">
        <div class="empty-state-icon">🔍</div>
        <h3 class="empty-state-title">No Movies Found</h3>
        <p class="empty-state-desc">Try selecting different genres or lowering the minimum rating filter.</p>
      </div>
    `;
    return;
  }

  movies.forEach(movie => {
    const card = document.createElement('div');
    card.className = 'movie-card';
    card.dataset.movieId = movie.movie_id;

    const posterSrc = movie.poster_url || `https://via.placeholder.com/300x450/192233/f0f6fc?text=${encodeURIComponent(movie.title)}`;
    const ratingDisplay = movie.vote_average ? `⭐ ${Number(movie.vote_average).toFixed(1)}` : '⭐ N/A';
    const genresDisplay = (movie.genres || []).slice(0, 2).join(' • ');

    card.innerHTML = `
      <div class="movie-card-poster-wrapper">
        <img class="movie-card-poster" src="${posterSrc}" alt="${escapeHtml(movie.title)}" loading="lazy" onerror="this.onerror=null; this.src='https://via.placeholder.com/300x450/141923/e50914?text=${encodeURIComponent(movie.title)}';" />
        <span class="movie-rating-badge">${ratingDisplay}</span>
      </div>
      <div class="movie-card-body">
        <h3 class="movie-card-title">${escapeHtml(movie.title)}</h3>
        <p class="movie-card-genres">${escapeHtml(genresDisplay)}</p>
      </div>
    `;

    elements.recsGrid.appendChild(card);
  });
}

// ---------------- Open Movie Details & "You Might Also Like" ----------------

async function openMovieDetails(movieId) {
  try {
    // Show modal in loading state first
    elements.modalTitle.textContent = 'Loading details...';
    elements.modalOverview.textContent = 'Fetching movie document from MongoDB Atlas & computing nearest neighbor similarity...';
    elements.modalGenres.innerHTML = '';
    elements.modalRecsTrack.innerHTML = '<div style="color:var(--text-muted); padding:1rem;">Calculating similar movies...</div>';
    elements.modalOverlay.classList.add('open');

    const res = await fetch(`${API_BASE}/movie/${movieId}?recs_limit=10`);
    if (!res.ok) throw new Error(`Movie details failed: HTTP ${res.status}`);

    const data = await res.json();
    const movie = data.movie || data;
    const recs = data.you_might_also_like || [];

    // Populate Modal Info
    elements.modalTitle.textContent = movie.title;
    elements.modalPoster.src = movie.poster_url || '';
    elements.modalPoster.alt = movie.title;
    elements.modalRating.textContent = movie.vote_average ? `⭐ ${Number(movie.vote_average).toFixed(1)}` : '⭐ 7.0';
    elements.modalYear.textContent = movie.release_date ? movie.release_date.split('-')[0] : 'Feature Film';
    elements.modalOverview.textContent = movie.overview || 'No synopsis provided for this title.';

    // Populate Genres
    elements.modalGenres.innerHTML = '';
    (movie.genres || []).forEach(g => {
      const tag = document.createElement('span');
      tag.className = 'modal-genre-tag';
      tag.textContent = g;
      elements.modalGenres.appendChild(tag);
    });

    // Populate "You Might Also Like" E-Commerce Bar
    elements.modalRecsTrack.innerHTML = '';
    if (recs.length === 0) {
      elements.modalRecsTrack.innerHTML = '<div style="color:var(--text-muted); padding:1rem;">No similar recommendations found for this title.</div>';
    } else {
      recs.forEach(rec => {
        const item = document.createElement('div');
        item.className = 'rec-item-card';
        item.dataset.movieId = rec.movie_id;

        const posterUrl = rec.poster_url || `https://via.placeholder.com/150x225/192233/f0f6fc?text=${encodeURIComponent(rec.title)}`;
        const recRating = rec.vote_average ? `⭐ ${Number(rec.vote_average).toFixed(1)}` : '';

        item.innerHTML = `
          <img class="rec-item-poster" src="${posterUrl}" alt="${escapeHtml(rec.title)}" loading="lazy" onerror="this.onerror=null; this.src='https://via.placeholder.com/150x225/141923/e50914?text=${encodeURIComponent(rec.title)}';" />
          <div class="rec-item-info">
            <h4 class="rec-item-title">${escapeHtml(rec.title)}</h4>
            <span class="rec-item-rating">${recRating}</span>
          </div>
        `;

        // Clicking a recommendation smoothly loads that recommendation in the modal!
        item.addEventListener('click', (e) => {
          e.stopPropagation();
          openMovieDetails(rec.movie_id);
        });

        elements.modalRecsTrack.appendChild(item);
      });
    }

  } catch (err) {
    showNotification(`Could not load movie: ${err.message}`, 'error');
  }
}

function closeMovieDetails() {
  elements.modalOverlay.classList.remove('open');
}

// ---------------- Title Search Autocomplete ----------------

function handleSearchInput(e) {
  const query = e.target.value.trim();
  elements.clearSearchBtn.hidden = !query;
  elements.getRecsBtn.disabled = !query;

  if (state.debounceTimer) clearTimeout(state.debounceTimer);

  if (query.length < 2) {
    hideSuggestions();
    return;
  }

  state.debounceTimer = setTimeout(() => {
    fetchSuggestions(query);
  }, 250);
}

async function fetchSuggestions(query) {
  if (state.currentSearchAbortController) {
    state.currentSearchAbortController.abort();
  }
  state.currentSearchAbortController = new AbortController();

  try {
    const res = await fetch(`${API_BASE}/movies?q=${encodeURIComponent(query)}&limit=6`, {
      signal: state.currentSearchAbortController.signal,
    });
    if (!res.ok) return;
    const data = await res.json();
    renderSuggestions(data.results);
  } catch (err) {
    if (err.name !== 'AbortError') {
      console.warn('Search error:', err);
    }
  }
}

function renderSuggestions(movies) {
  if (!movies || movies.length === 0) {
    hideSuggestions();
    return;
  }

  elements.suggestionsDropdown.innerHTML = '';
  movies.forEach(m => {
    const item = document.createElement('div');
    item.className = 'suggestion-item';
    item.dataset.movieId = m.movie_id;
    item.textContent = m.title;

    item.addEventListener('click', () => {
      elements.searchInput.value = m.title;
      hideSuggestions();
      openMovieDetails(m.movie_id);
    });

    elements.suggestionsDropdown.appendChild(item);
  });

  elements.suggestionsDropdown.hidden = false;
}

function hideSuggestions() {
  elements.suggestionsDropdown.hidden = true;
  elements.suggestionsDropdown.innerHTML = '';
}

function handleSearchKeydown(e) {
  if (e.key === 'Escape') {
    hideSuggestions();
  } else if (e.key === 'Enter') {
    e.preventDefault();
    const query = elements.searchInput.value.trim();
    if (query) {
      executeTitleSearch(query);
    }
  }
}

// ---------------- Execute Title Search ----------------

async function executeTitleSearch(query) {
  const trimmed = (query || '').trim();
  if (!trimmed) return;

  hideSuggestions();
  showLoading(true);
  hideNotification();

  try {
    const res = await fetch(`${API_BASE}/movies?q=${encodeURIComponent(trimmed)}&limit=18`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    elements.resultsHeading.textContent = `Search Results for "${trimmed}"`;
    elements.resultsSubtitle.textContent = `Found ${data.count} movies matching "${trimmed}". Click any movie to view full details and similar recommendations.`;
    elements.resultsBadge.hidden = false;
    elements.resultsCountText.textContent = `${data.count} movies`;

    renderMoviesGrid(data.results);
    scrollToResults();
  } catch (err) {
    showNotification(`Could not search movies: ${err.message}`, 'error');
  } finally {
    showLoading(false);
  }
}

// ---------------- Scroll Helper ----------------

function scrollToResults() {
  const section = document.getElementById('recommendations-section');
  if (section) {
    section.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}


// ---------------- Utilities ----------------

function showLoading(show) {
  elements.loadingSpinner.hidden = !show;
  if (show) {
    elements.initialEmptyState.hidden = true;
  }
}

function showNotification(msg, type = 'info') {
  elements.notificationMsg.textContent = msg;
  elements.notificationBanner.hidden = false;
}

function hideNotification() {
  elements.notificationBanner.hidden = true;
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}
