"""Изоляция Qt-настроек: тесты не меняют рабочий INI пользователя."""
import os
import pytest

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')


@pytest.fixture(autouse=True)
def isolated_application_settings(tmp_path,monkeypatch):
    """Перенаправить каждый тест в собственный временный QSettings INI."""
    monkeypatch.setenv('WC_ANALYSIS_SETTINGS',str(tmp_path/'settings.ini'))
