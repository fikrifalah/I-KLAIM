/* =============================================================================
   I-KLAIM - DASHBOARD FRONTEND LOGIC (JS)
   ============================================================================= */

// State Management
let currentPage = 1;
const perPage = 10;
let currentFilter = 'all';
let searchQuery = '';
let shapChartInstance = null;

// DOM Elements
const bodyStats = {
    total: document.getElementById('stat-total-claims'),
    fraud: document.getElementById('stat-total-fraud'),
    rate: document.getElementById('stat-fraud-rate'),
    los: document.getElementById('stat-avg-los')
};

const claimsTableBody = document.getElementById('claims-table-body');
const searchInput = document.getElementById('search-input');
const filterBtns = document.querySelectorAll('.btn-filter');
const paginationInfo = document.getElementById('pagination-info');
const btnPrevPage = document.getElementById('btn-prev-page');
const btnNextPage = document.getElementById('btn-next-page');

// Modal Elements
const modalDetail = document.getElementById('modal-detail');
const modalPredict = document.getElementById('modal-predict');
const btnCloseDetail = document.getElementById('btn-close-detail');
const btnClosePredict = document.getElementById('btn-close-predict');
const btnCancelPredict = document.getElementById('btn-cancel-predict');
const btnOpenPredictModal = document.getElementById('btn-open-predict-modal');
const btnPredictHeader = document.getElementById('btn-predict-header');

// Form & Autofill Elements
const formPredict = document.getElementById('form-predict-claim');
const btnFillSafe = document.getElementById('btn-fill-safe');
const btnFillFraud = document.getElementById('btn-fill-fraud');

// Document Ready
document.addEventListener('DOMContentLoaded', () => {
    // Initial Loads
    fetchStats();
    fetchClaims();

    // Event Listeners
    setupEventListeners();
});

// Setup Events
function setupEventListeners() {
    // Searching with debounce
    let searchDebounce;
    searchInput.addEventListener('input', (e) => {
        clearTimeout(searchDebounce);
        searchQuery = e.target.value;
        searchDebounce = setTimeout(() => {
            currentPage = 1;
            fetchClaims();
        }, 300);
    });

    // Filtering
    filterBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            filterBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            const filterVal = btn.getAttribute('data-filter');
            currentFilter = filterVal === 'all' ? 'all' : parseInt(filterVal);
            currentPage = 1;
            fetchClaims();
        });
    });

    // Pagination
    btnPrevPage.addEventListener('click', () => {
        if (currentPage > 1) {
            currentPage--;
            fetchClaims();
        }
    });

    btnNextPage.addEventListener('click', () => {
        currentPage++;
        fetchClaims();
    });

    // Modals open/close
    const closeDetail = () => modalDetail.classList.remove('open');
    const openPredict = () => {
        formPredict.reset();
        modalPredict.classList.add('open');
    };
    const closePredict = () => modalPredict.classList.remove('open');

    btnCloseDetail.addEventListener('click', closeDetail);
    modalDetail.addEventListener('click', (e) => {
        if (e.target === modalDetail) closeDetail();
    });

    btnOpenPredictModal.addEventListener('click', (e) => {
        e.preventDefault();
        openPredict();
    });
    btnPredictHeader.addEventListener('click', openPredict);

    btnClosePredict.addEventListener('click', closePredict);
    btnCancelPredict.addEventListener('click', closePredict);
    modalPredict.addEventListener('click', (e) => {
        if (e.target === modalPredict) closePredict();
    });

    // Autofill actions
    btnFillSafe.addEventListener('click', () => autofillForm('safe'));
    btnFillFraud.addEventListener('click', () => autofillForm('fraud'));

    // Form Submit
    formPredict.addEventListener('submit', handlePredictSubmit);
}

// Fetch Stats from Backend
async function fetchStats() {
    try {
        const response = await fetch('/api/stats');
        const data = await response.json();
        
        bodyStats.total.innerText = data.total_claims.toLocaleString();
        bodyStats.fraud.innerText = data.total_fraud.toLocaleString();
        bodyStats.rate.innerText = (data.fraud_rate * 100).toFixed(2) + '%';
        bodyStats.los.innerText = data.avg_length_of_stay.toFixed(1) + ' days';
    } catch (err) {
        console.error('Error fetching stats:', err);
        showToast('Failed to fetch dashboard metrics', 'danger');
    }
}

// Fetch Claims from Backend
async function fetchClaims() {
    try {
        let url = `/api/claims?page=${currentPage}&per_page=${perPage}`;
        if (currentFilter !== 'all') {
            url += `&status=${currentFilter}`;
        }
        if (searchQuery) {
            url += `&search=${encodeURIComponent(searchQuery)}`;
        }

        const response = await fetch(url);
        const data = await response.json();
        
        renderClaimsTable(data.claims);
        updatePaginationUI(data);
    } catch (err) {
        console.error('Error fetching claims:', err);
        claimsTableBody.innerHTML = `<tr><td colspan="8" class="text-center text-danger">Failed to load claims. Make sure backend is running.</td></tr>`;
    }
}

// Render Claims List
function renderClaimsTable(claims) {
    if (claims.length === 0) {
        claimsTableBody.innerHTML = `<tr><td colspan="8" class="text-center text-muted">No claims found.</td></tr>`;
        return;
    }

    claimsTableBody.innerHTML = '';
    claims.forEach(c => {
        const tr = document.createElement('tr');
        
        const badgeClass = c.predicted_label === 1 ? 'badge-danger' : 'badge-success';
        const badgeLabel = c.predicted_label === 1 ? 'FRAUD' : 'SAFE';
        
        const formattedTarif = new Intl.NumberFormat('id-ID', {
            style: 'currency',
            currency: 'IDR',
            maximumFractionDigits: 0
        }).format(c.tarif_dasar_inacbg || 0);

        tr.innerHTML = `
            <td class="font-mono">${c.id_kunjungan}</td>
            <td>${c.jenis_faskes_rs}</td>
            <td>${c.poli_tujuan || 'N/A'}</td>
            <td>${c.lama_dirawat} days</td>
            <td>${formattedTarif}</td>
            <td class="font-mono font-bold">${(c.fraud_probability * 100).toFixed(2)}%</td>
            <td><span class="badge ${badgeClass}">${badgeLabel}</span></td>
            <td>
                <button class="btn-sm btn-outline btn-view-detail" data-id="${c.id}">
                    <i class="fa-solid fa-chart-simple"></i> Analyze
                </button>
            </td>
        `;
        claimsTableBody.appendChild(tr);
    });

    // Attach listeners to view buttons
    document.querySelectorAll('.btn-view-detail').forEach(btn => {
        btn.addEventListener('click', () => {
            const claimId = btn.getAttribute('data-id');
            showClaimDetails(claimId);
        });
    });
}

// Update Pagination Controls
function updatePaginationUI(data) {
    const start = (data.page - 1) * data.per_page + 1;
    const end = Math.min(start + data.claims.length - 1, data.total_count);
    
    if (data.total_count === 0) {
        paginationInfo.innerText = 'Showing 0 of 0 entries';
    } else {
        paginationInfo.innerText = `Showing ${start}-${end} of ${data.total_count} entries`;
    }
    
    btnPrevPage.disabled = data.page <= 1;
    btnNextPage.disabled = data.page >= data.total_pages;
    document.getElementById('current-page-display').innerText = data.page;
}

// Fetch and Show Detailed Modal
async function showClaimDetails(claimId) {
    try {
        const response = await fetch(`/api/claims/${claimId}`);
        const c = await response.json();
        
        // Populate modal text
        document.getElementById('det-kunjungan-id').innerText = c.id_kunjungan;
        document.getElementById('det-peserta-id').innerText = c.id_peserta;
        document.getElementById('det-tgl-masuk').innerText = c.raw_data.Tgl_Masuk || 'N/A';
        document.getElementById('det-tgl-pulang').innerText = c.raw_data.Tgl_Pulang || 'N/A';
        
        document.getElementById('det-faskes-jenis').innerText = c.jenis_faskes_rs;
        document.getElementById('det-poli-tujuan').innerText = c.poli_tujuan || 'N/A';
        document.getElementById('det-provinsi-rs').innerText = c.raw_data.Provinsi_RS || 'N/A';
        document.getElementById('det-tipe-rs').innerText = c.raw_data.Tipe_Kelas_RS || 'N/A';
        
        document.getElementById('det-lama-dirawat').innerText = `${c.lama_dirawat} days`;
        
        const formattedTarif = new Intl.NumberFormat('id-ID', {
            style: 'currency',
            currency: 'IDR',
            maximumFractionDigits: 0
        }).format(c.tarif_dasar_inacbg || 0);
        document.getElementById('det-tarif-inacbg').innerText = formattedTarif;
        document.getElementById('det-icd10-utama').innerText = c.raw_data.Kode_ICD10_Utama || 'N/A';
        document.getElementById('det-inacbg-code').innerText = c.raw_data.KODE_INACBG || 'N/A';

        // Verdict details
        const badge = document.getElementById('det-verdict-badge');
        const radial = document.querySelector('.verdict-banner');
        
        if (c.predicted_label === 1) {
            badge.innerText = 'FRAUD';
            badge.className = 'verdict-badge fraud';
            radial.className = 'verdict-banner fraud-banner';
        } else {
            badge.innerText = 'SAFE';
            badge.className = 'verdict-badge safe';
            radial.className = 'verdict-banner';
        }
        
        document.getElementById('det-fraud-proba-display').innerText = (c.fraud_probability * 100).toFixed(2) + '%';
        
        // Render SHAP List & Chart
        renderSHAPDetails(c.shap_explanations);
        
        // Open Modal
        modalDetail.classList.add('open');
    } catch (err) {
        console.error('Error loading detail:', err);
        showToast('Failed to load claim detail analysis', 'danger');
    }
}

// Render SHAP features
function renderSHAPDetails(reasons) {
    const listContainer = document.getElementById('shap-reasons-list');
    listContainer.innerHTML = '';
    
    if (!reasons || reasons.length === 0) {
        listContainer.innerHTML = '<p class="text-center text-muted">No key SHAP drivers computed.</p>';
        if (shapChartInstance) shapChartInstance.destroy();
        return;
    }
    
    // Sort high impact first
    reasons.forEach(r => {
        const item = document.createElement('div');
        item.className = 'shap-item';
        
        item.innerHTML = `
            <div class="shap-rank">${r.rank}</div>
            <div class="shap-info">
                <h4>${r.feature}</h4>
                <p>Value provided: <span class="font-mono">${r.value_provided !== null ? r.value_provided : 'None'}</span></p>
            </div>
            <div class="shap-impact">${r.impact_score > 0 ? '+' : ''}${r.impact_score.toFixed(4)}</div>
        `;
        listContainer.appendChild(item);
    });

    // Render visual bar chart using Chart.js
    const labels = reasons.map(r => r.feature);
    const values = reasons.map(r => r.impact_score);
    const backgroundColors = values.map(v => v > 0 ? 'rgba(239, 68, 68, 0.75)' : 'rgba(34, 197, 94, 0.75)');
    const borderColors = values.map(v => v > 0 ? 'rgb(239, 68, 68)' : 'rgb(34, 197, 94)');

    if (shapChartInstance) {
        shapChartInstance.destroy();
    }

    const ctx = document.getElementById('shap-chart').getContext('2d');
    shapChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                data: values,
                backgroundColor: backgroundColors,
                borderColor: borderColors,
                borderWidth: 1.5,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `Impact Score: ${context.parsed.x.toFixed(4)}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.08)' },
                    ticks: { color: '#94a3b8' }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#f1f5f9', font: { weight: '600' } }
                }
            }
        }
    });
}

// Handle Form Submission for Prediction
async function handlePredictSubmit(e) {
    e.preventDefault();
    
    const submitBtn = document.getElementById('btn-submit-predict');
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<i class="fa-solid fa-spinner animate-spin"></i> Processing...';
    
    // Construct record dict
    const record = {
        'ID_Kunjungan': document.getElementById('f-kunjungan').value || null,
        'ID_Peserta': document.getElementById('f-peserta').value || null,
        'Bobot_Faktor': parseFloat(document.getElementById('f-bobot').value),
        'Tgl_Masuk': document.getElementById('f-tgl-masuk').value,
        'Tgl_Pulang': document.getElementById('f-tgl-pulang').value,
        'Jenis_Faskes_RS': document.getElementById('f-faskes').value,
        'Tipe_Kelas_RS': document.getElementById('f-tipe-rs').value,
        'Provinsi_RS': document.getElementById('f-provinsi').value,
        'KabKota_RS': document.getElementById('f-kabkota').value,
        'Tingkat_Pelayanan': document.getElementById('f-pelayanan').value,
        'Poli_Tujuan': document.getElementById('f-poli').value,
        'Jenis_Peserta': document.getElementById('f-peserta-jenis').value,
        'Kelas_Perawatan': document.getElementById('f-kelas').value,
        'Status_Pulang': document.getElementById('f-status-pulang').value,
        'Kode_ICD10_Utama': document.getElementById('f-icd10-utama').value,
        'KODE_INACBG': document.getElementById('f-inacbg-code').value,
        'Tarif_Dasar_INACBG': parseInt(document.getElementById('f-inacbg-tarif').value),
        'Kepemilikan_RS': document.getElementById('f-kepemilikan').value,
        
        // Potential phantom billing inputs
        'Tindakan_ICD9CM': document.getElementById('f-tindakan-icd9').value || null,
        'Tarif_Prosedur_Khusus': parseInt(document.getElementById('f-tarif-prosedur').value || 0),
        'Kode_Prosedur_Khusus': document.getElementById('f-kode-prosedur').value || null,
        'Tarif_Obat_Khusus': parseInt(document.getElementById('f-tarif-obat').value || 0),
        'Kode_Obat_Khusus': document.getElementById('f-kode-obat').value || null
    };

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ record })
        });
        const data = await response.json();

        if (data.success) {
            showToast('Claim predicted successfully!', 'success');
            modalPredict.classList.remove('open');
            
            // Reload components
            fetchStats();
            fetchClaims();
            
            // Immediately open detail modal of new claim
            setTimeout(() => {
                showClaimDetails(data.claim_id);
            }, 300);
        } else {
            showToast(data.message || 'Failed to analyze claim.', 'danger');
        }
    } catch (err) {
        console.error('Error predicting claim:', err);
        showToast('Server error during prediction execution.', 'danger');
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerHTML = '<i class="fa-solid fa-bolt"></i> Run Prediction';
    }
}

// Autofill Templates helper
function autofillForm(type) {
    if (type === 'safe') {
        document.getElementById('f-kunjungan').value = 'KUNJ-OK' + Math.floor(Math.random() * 100000);
        document.getElementById('f-peserta').value = 'PES-OK' + Math.floor(Math.random() * 100000);
        document.getElementById('f-bobot').value = '18.5';
        document.getElementById('f-tgl-masuk').value = '2026-06-01';
        document.getElementById('f-tgl-pulang').value = '2026-06-02';
        document.getElementById('f-faskes').value = 'Rumah sakit';
        document.getElementById('f-tipe-rs').value = 'RS Swasta Setara Type C';
        document.getElementById('f-provinsi').value = 'JAWA BARAT';
        document.getElementById('f-kabkota').value = 'KOTA BANDUNG';
        document.getElementById('f-pelayanan').value = 'RJTL';
        document.getElementById('f-poli').value = 'THT';
        document.getElementById('f-peserta-jenis').value = 'PPU';
        document.getElementById('f-kelas').value = 'Kelas 2';
        document.getElementById('f-status-pulang').value = 'Sehat';
        document.getElementById('f-icd10-utama').value = 'H66.9';
        document.getElementById('f-inacbg-code').value = 'Q-5-38-0';
        document.getElementById('f-inacbg-tarif').value = '350000';
        document.getElementById('f-kepemilikan').value = 'Swasta';
        
        document.getElementById('f-tindakan-icd9').value = '93.57';
        document.getElementById('f-tarif-prosedur').value = '0';
        document.getElementById('f-kode-prosedur').value = 'NONE';
        document.getElementById('f-tarif-obat').value = '0';
        document.getElementById('f-kode-obat').value = 'NONE';
        showToast('Safely structured claim template applied.', 'success');
    } else {
        // Suspicious: Phantom billing (Tarif_Prosedur_Khusus > 0 but Kode_Prosedur_Khusus is blank/NONE)
        document.getElementById('f-kunjungan').value = 'KUNJ-SUS' + Math.floor(Math.random() * 100000);
        document.getElementById('f-peserta').value = 'PES-SUS' + Math.floor(Math.random() * 100000);
        document.getElementById('f-bobot').value = '82.4';
        document.getElementById('f-tgl-masuk').value = '2026-05-10';
        document.getElementById('f-tgl-pulang').value = '2026-05-11';
        document.getElementById('f-faskes').value = 'Rumah sakit';
        document.getElementById('f-tipe-rs').value = 'RS Swasta Setara Type B';
        document.getElementById('f-provinsi').value = 'SUMATERA SELATAN';
        document.getElementById('f-kabkota').value = 'KOTA PALEMBANG';
        document.getElementById('f-pelayanan').value = 'RJTL';
        document.getElementById('f-poli').value = 'BED';
        document.getElementById('f-peserta-jenis').value = 'PPU';
        document.getElementById('f-kelas').value = 'Kelas 1';
        document.getElementById('f-status-pulang').value = 'Sehat';
        document.getElementById('f-icd10-utama').value = 'Z48';
        document.getElementById('f-inacbg-code').value = 'Z-3-27-0';
        document.getElementById('f-inacbg-tarif').value = '890000';
        document.getElementById('f-kepemilikan').value = 'Swasta';
        
        // Triggers Phantom Billing rule: high tarif with blank code
        document.getElementById('f-tindakan-icd9').value = 'NONE';
        document.getElementById('f-tarif-prosedur').value = '1750000';
        document.getElementById('f-kode-prosedur').value = 'NONE';
        document.getElementById('f-tarif-obat').value = '2200000';
        document.getElementById('f-kode-obat').value = 'NONE';
        showToast('Suspicious claim template (triggers phantom billing rules) applied.', 'success');
    }
}

// Display notification toast
function showToast(message, type = 'success') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    
    const icon = type === 'success' ? 'fa-circle-check' : 'fa-circle-exclamation';
    
    toast.innerHTML = `
        <i class="fa-solid ${icon}"></i>
        <span>${message}</span>
    `;
    
    container.appendChild(toast);
    
    // Animate in
    setTimeout(() => toast.classList.add('show'), 50);
    
    // Remove after 3.5s
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 300);
    }, 3500);
}
