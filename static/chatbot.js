// ── KrishiAI Chatbot ──
const toggleBtn  = document.getElementById('cb-toggle');
const closeBtn   = document.getElementById('cb-close');
const clearBtn   = document.getElementById('cb-clear');
const window_    = document.getElementById('cb-window');
const input      = document.getElementById('cb-input');
const sendBtn    = document.getElementById('cb-send');
const messages   = document.getElementById('cb-messages');
const badge      = document.getElementById('cb-badge');

let unread = 0;

toggleBtn.addEventListener('click', () => {
  const open = window_.classList.toggle('cb-open');
  toggleBtn.querySelector('i').className = open ? 'fas fa-times' : 'fas fa-robot';
  if (open) { unread = 0; badge.style.display = 'none'; input.focus(); }
});

closeBtn.addEventListener('click', () => {
  window_.classList.remove('cb-open');
  toggleBtn.querySelector('i').className = 'fas fa-robot';
});

clearBtn.addEventListener('click', () => {
  messages.innerHTML = '';
  addMsg('bot', '👋 Chat clear ho gaya! Koi naya sawaal poochho 😊');
});

sendBtn.addEventListener('click', sendMessage);
input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } });

// Quick suggestion chips
document.querySelectorAll('.cb-chip').forEach(chip => {
  chip.addEventListener('click', () => {
    input.value = chip.textContent;
    sendMessage();
  });
});

function sendMessage() {
  const text = input.value.trim();
  if (!text) return;
  addMsg('user', text);
  input.value = '';
  showTyping();

  fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message: text })
  })
  .then(r => r.json())
  .then(data => {
    removeTyping();
    addMsg('bot', data.reply);
    if (!window_.classList.contains('cb-open')) {
      unread++;
      badge.textContent = unread;
      badge.style.display = 'flex';
    }
  })
  .catch(() => {
    removeTyping();
    addMsg('bot', '⚠️ Server se connect nahi ho pa raha. Flask server run hai? `python app.py`');
  });
}

function addMsg(role, text) {
  const wrap = document.createElement('div');
  wrap.className = `cb-msg cb-${role}`;

  if (role === 'bot') {
    wrap.innerHTML = `
      <div class="cb-avatar"><i class="fas fa-robot"></i></div>
      <div class="cb-bubble">${formatText(text)}</div>`;
  } else {
    wrap.innerHTML = `<div class="cb-bubble">${escHtml(text)}</div>`;
  }

  messages.appendChild(wrap);
  messages.scrollTop = messages.scrollHeight;
}

function showTyping() {
  const t = document.createElement('div');
  t.className = 'cb-msg cb-bot cb-typing-wrap';
  t.id = 'cb-typing';
  t.innerHTML = `
    <div class="cb-avatar"><i class="fas fa-robot"></i></div>
    <div class="cb-bubble cb-typing"><span></span><span></span><span></span></div>`;
  messages.appendChild(t);
  messages.scrollTop = messages.scrollHeight;
}

function removeTyping() {
  const t = document.getElementById('cb-typing');
  if (t) t.remove();
}

function formatText(text) {
  return escHtml(text)
    .replace(/\n/g, '<br>')
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/•/g, '<span style="color:#2ecc71;font-weight:700;">•</span>');
}

function escHtml(t) {
  return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
