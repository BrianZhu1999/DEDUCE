(() => {
  const language = document.querySelector('#language');
  let lang = 'en';

  function updateLanguage() {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    document.querySelectorAll('[data-zh][data-en]').forEach((node) => {
      node.innerHTML = node.dataset[lang];
    });
    language.textContent = lang === 'zh' ? 'EN' : '中文';
    language.setAttribute('aria-label', lang === 'zh' ? 'Switch to English' : '切换为中文');
  }

  language.addEventListener('click', () => {
    lang = lang === 'zh' ? 'en' : 'zh';
    updateLanguage();
  });
  updateLanguage();
})();
