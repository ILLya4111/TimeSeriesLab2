"""
Лабораторна робота №2: Статистичне навчання за Big Data Time Series
Автор: Ващишин Ілля Леонідович
Група: ІО-25
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import requests
from datetime import datetime
import json
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10


class TimeSeriesAnalyzer:
    """Клас для аналізу та обробки часових рядів"""

    def __init__(self):
        self.data = None
        self.cleaned_data = None
        self.data_source = None
        self.column_name = None

    #Отримання даних

    def get_data_source(self):
        """Вибір джерела даних"""
        print("\nВИБІР ДЖЕРЕЛА ДАНИХ")
        print("1 - Парсинг реальних даних з API НБУ")
        print("2 - Синтез штучних даних")

        while True:
            choice = input("\nВаш вибір (1 або 2): ").strip()
            if choice in ['1', '2']:
                return choice
            print("Помилка! Введіть 1 або 2")

    def parse_currency_data(self):
        """Парсинг реальних даних про валютні курси з API НБУ"""
        print("\nПАРСИНГ ДАНИХ З API НБУ")

        currencies = {
            '1': ('USD', 840),
            '2': ('EUR', 978),
            '3': ('PLN', 985)
        }

        print("\nОберіть валюту:")
        print("1 - USD (долар США)")
        print("2 - EUR (євро)")
        print("3 - PLN (польський злотий)")

        while True:
            choice = input("\nВаш вибір (1-3): ").strip()
            if choice in currencies:
                currency_name, currency_code = currencies[choice]
                break
            print("Помилка! Введіть число від 1 до 3")

        end_date = datetime.now()
        start_date = end_date - pd.Timedelta(days=365)

        print(f"\nЗавантаження даних {currency_name}...")
        print(f"Період: {start_date.strftime('%Y-%m-%d')} - {end_date.strftime('%Y-%m-%d')}")

        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        rates = []
        valid_dates = []

        for i, date in enumerate(dates):
            if i % 50 == 0:
                print(f"Прогрес: {i}/{len(dates)} днів")

            date_str = date.strftime('%Y%m%d')
            url = f'https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange?valcode={currency_name}&date={date_str}&json'

            try:
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    if data and len(data) > 0:
                        rates.append(data[0]['rate'])
                        valid_dates.append(date)
            except:
                continue
            if i % 10 == 0:
                import time
                time.sleep(0.1)

        if len(rates) == 0:
            print("\nПомилка: не вдалося отримати дані!")
            return None

        df = pd.DataFrame({
            'date': valid_dates,
            'value': rates
        })

        self.data = df['value'].values
        self.data_source = f'parsed_{currency_name}'
        self.column_name = currency_name

        filename = f'parsed_{currency_name}_data.csv'
        df.to_csv(filename, index=False, encoding='utf-8')

        print(f"\nПарсинг завершено успішно!")
        print(f"Отримано {len(rates)} записів")
        print(f"Збережено у файл: {filename}")

        return self.data

    def synthesize_data(self):
        """Синтез штучних даних"""
        print("\nСИНТЕЗ ШТУЧНИХ ДАНИХ")

        print("\nОберіть тип тренду:")
        print("1 - Квадратичний")
        print("2 - Лінійний")

        while True:
            trend_choice = input("\nТип тренду (1 або 2): ").strip()
            if trend_choice in ['1', '2']:
                break
            print("Помилка! Введіть 1 або 2")

        print("\nОберіть тип похибки:")
        print("1 - Нормальна")
        print("2 - Експоненційна")

        while True:
            noise_choice = input("\nТип похибки (1 або 2): ").strip()
            if noise_choice in ['1', '2']:
                break
            print("Помилка! Введіть 1 або 2")

        n = 500
        x = np.linspace(0, 10, n)

        if trend_choice == '1':
            trend = 1.5 * x**2 + 2 * x + 40
            trend_name = "квадратичний"
        else:
            trend = 4 * x + 35
            trend_name = "лінійний"

        if noise_choice == '1':
            noise = np.random.normal(0, 2, n)
            noise_name = "нормальна"
        else:
            noise = np.random.exponential(1.5, n) - 1.5
            noise_name = "експоненційна"

        synthetic_data = trend + noise

        self.data = synthetic_data
        self.data_source = f'synthetic_{trend_name}_{noise_name}'
        self.column_name = f'{trend_name}+{noise_name}'

        print(f"\nСинтез завершено успішно!")
        print(f"Тренд: {trend_name}")
        print(f"Похибка: {noise_name}")
        print(f"Розмір вибірки: {n}")

        return self.data

    #Виявлення та очищення аномалій

    def add_anomalies(self, data, anomaly_rate=0.05):
        """Додавання аномалій до даних"""
        n = len(data)
        n_anomalies = int(n * anomaly_rate)

        anomaly_data = data.copy()
        anomaly_indices = np.random.choice(n, n_anomalies, replace=False)

        data_std = np.std(data)
        data_mean = np.mean(data)

        for idx in anomaly_indices:
            if np.random.rand() > 0.5:
                anomaly_data[idx] = data_mean + np.random.uniform(4, 6) * data_std
            else:
                anomaly_data[idx] = data_mean - np.random.uniform(4, 6) * data_std

        print(f"\nДодано {n_anomalies} аномалій ({anomaly_rate*100:.1f}%)")
        return anomaly_data, anomaly_indices

    def detect_anomalies_zscore(self, data, threshold=3):
        """Виявлення аномалій методом Z-score"""
        mean = np.mean(data)
        std = np.std(data)
        z_scores = np.abs((data - mean) / std)
        anomalies = z_scores > threshold
        return anomalies

    def detect_anomalies_iqr(self, data):
        """Виявлення аномалій методом IQR"""
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        anomalies = (data < lower_bound) | (data > upper_bound)
        return anomalies

    def clean_anomalies(self, data, method='median'):
        """Очищення даних від аномалій"""
        print("\nОЧИЩЕННЯ ВІД АНОМАЛІЙ")

        anomalies_zscore = self.detect_anomalies_zscore(data)
        anomalies_iqr = self.detect_anomalies_iqr(data)

        anomalies = anomalies_zscore | anomalies_iqr
        n_anomalies = np.sum(anomalies)

        print(f"\nВиявлено аномалій:")
        print(f"  Z-score метод: {np.sum(anomalies_zscore)}")
        print(f"  IQR метод: {np.sum(anomalies_iqr)}")
        print(f"  Всього (об'єднано): {n_anomalies} ({n_anomalies/len(data)*100:.2f}%)")

        cleaned_data = data.copy()

        if method == 'median':
            median_value = np.median(data[~anomalies])
            cleaned_data[anomalies] = median_value
            print(f"\nАномалії замінено медіаною: {median_value:.4f}")
        elif method == 'interpolation':
            indices = np.arange(len(data))
            cleaned_data[anomalies] = np.interp(
                indices[anomalies],
                indices[~anomalies],
                data[~anomalies]
            )
            print(f"\nАномалії замінено інтерполяцією")

        return cleaned_data, anomalies

    #Статистичні характеристики

    def calculate_statistics(self, data, name="Dataset"):
        """Розрахунок статистичних характеристик"""
        return {
            'name': name,
            'mean': np.mean(data),
            'variance': np.var(data, ddof=1),
            'std': np.std(data, ddof=1),
            'min': np.min(data),
            'max': np.max(data),
            'median': np.median(data),
            'size': len(data)
        }

    def print_statistics(self, stats):
        """Виведення статистичних характеристик"""
        print(f"\n--- {stats['name']} ---")
        print(f"Розмір вибірки: {stats['size']}")
        print(f"Середнє: {stats['mean']:.4f}")
        print(f"Медіана: {stats['median']:.4f}")
        print(f"Дисперсія: {stats['variance']:.4f}")
        print(f"СКВ: {stats['std']:.4f}")
        print(f"Мін: {stats['min']:.4f}")
        print(f"Макс: {stats['max']:.4f}")

    #МНК та оптимізація моделі

    def fit_polynomial_model(self, data, degree):
        """МНК для поліноміальної моделі"""
        x = np.arange(len(data))
        coeffs = np.polyfit(x, data, degree)
        model = np.poly1d(coeffs)
        predictions = model(x)

        residuals = data - predictions
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((data - np.mean(data))**2)
        r2 = 1 - (ss_res / ss_tot)

        mae = np.mean(np.abs(residuals))
        rmse = np.sqrt(np.mean(residuals**2))

        return {
            'model': model,
            'coeffs': coeffs,
            'predictions': predictions,
            'r2': r2,
            'mae': mae,
            'rmse': rmse,
            'degree': degree
        }

    def optimize_model(self, data, max_degree=5):
        """Оптимізація моделі за R²"""
        print("\nОПТИМІЗАЦІЯ МОДЕЛІ")

        results = []

        for degree in range(1, max_degree + 1):
            result = self.fit_polynomial_model(data, degree)
            results.append(result)

            print(f"\nПоліном {degree}-го порядку:")
            print(f"  R² = {result['r2']:.6f}")
            print(f"  MAE = {result['mae']:.4f}")
            print(f"  RMSE = {result['rmse']:.4f}")

        best_idx = np.argmax([r['r2'] for r in results])
        best_model = results[best_idx]

        print(f"\nОПТИМАЛЬНА МОДЕЛЬ: Поліном {best_model['degree']}-го порядку")
        print(f"  R² = {best_model['r2']:.6f}")
        print(f"  MAE = {best_model['mae']:.4f}")
        print(f"  RMSE = {best_model['rmse']:.4f}")

        return best_model, results

    #Екстраполяція

    def extrapolate(self, model, data_length, extrapolate_ratio=0.5):
        """Прогнозування (екстраполяція)"""
        n_forecast = int(data_length * extrapolate_ratio)
        x_forecast = np.arange(data_length, data_length + n_forecast)
        forecast = model['model'](x_forecast)

        print(f"\nПрогноз на {n_forecast} точок ({extrapolate_ratio*100:.0f}% від вибірки)")

        return x_forecast, forecast

    #Візуалізація

    def visualize_results(self, original_data, cleaned_data, anomalies,
                         best_model, all_models, x_forecast, forecast):
        """Комплексна візуалізація результатів"""
        fig = plt.figure(figsize=(18, 12))

        x_original = np.arange(len(original_data))
        x_cleaned = np.arange(len(cleaned_data))

        # 1. Оригінальні дані з аномаліями
        ax1 = plt.subplot(3, 3, 1)
        ax1.plot(x_original, original_data, 'b-', alpha=0.6, linewidth=1, label='Дані')
        if np.any(anomalies):
            ax1.scatter(x_original[anomalies], original_data[anomalies],
                       c='red', s=50, marker='x', linewidths=2, label='Аномалії')
        ax1.set_title('Оригінальні дані з аномаліями', fontweight='bold')
        ax1.set_xlabel('Індекс')
        ax1.set_ylabel('Значення')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Порівняння до/після очищення
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(x_original, original_data, 'r-', alpha=0.5, linewidth=1, label='До очищення')
        ax2.plot(x_cleaned, cleaned_data, 'g-', alpha=0.7, linewidth=1.5, label='Після очищення')
        ax2.set_title('Порівняння: до/після очищення', fontweight='bold')
        ax2.set_xlabel('Індекс')
        ax2.set_ylabel('Значення')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Гістограма розподілу
        ax3 = plt.subplot(3, 3, 3)
        ax3.hist(original_data, bins=40, alpha=0.5, color='red', edgecolor='black', label='До')
        ax3.hist(cleaned_data, bins=40, alpha=0.5, color='green', edgecolor='black', label='Після')
        ax3.set_title('Розподіл значень', fontweight='bold')
        ax3.set_xlabel('Значення')
        ax3.set_ylabel('Частота')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Порівняння моделей різних порядків
        ax4 = plt.subplot(3, 3, 4)
        ax4.plot(x_cleaned, cleaned_data, 'k.', alpha=0.3, markersize=3, label='Дані')
        colors = ['blue', 'green', 'orange', 'purple', 'brown']
        for i, model in enumerate(all_models):
            ax4.plot(x_cleaned, model['predictions'],
                    color=colors[i], linewidth=1.5, alpha=0.7,
                    label=f"Deg {model['degree']} (R²={model['r2']:.3f})")
        ax4.set_title('Порівняння моделей', fontweight='bold')
        ax4.set_xlabel('Індекс')
        ax4.set_ylabel('Значення')
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)

        # 5. Оптимальна модель
        ax5 = plt.subplot(3, 3, 5)
        ax5.plot(x_cleaned, cleaned_data, 'b.', alpha=0.4, markersize=4, label='Дані')
        ax5.plot(x_cleaned, best_model['predictions'], 'r-', linewidth=2, label='Модель')
        ax5.set_title(f"Оптимальна модель (deg={best_model['degree']}, R²={best_model['r2']:.4f})",
                     fontweight='bold')
        ax5.set_xlabel('Індекс')
        ax5.set_ylabel('Значення')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. Залишки (residuals)
        ax6 = plt.subplot(3, 3, 6)
        residuals = cleaned_data - best_model['predictions']
        ax6.scatter(x_cleaned, residuals, alpha=0.5, s=20)
        ax6.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax6.set_title('Залишки моделі', fontweight='bold')
        ax6.set_xlabel('Індекс')
        ax6.set_ylabel('Залишок')
        ax6.grid(True, alpha=0.3)

        # 7. Екстраполяція
        ax7 = plt.subplot(3, 3, 7)
        ax7.plot(x_cleaned, cleaned_data, 'b-', linewidth=1.5, label='Історичні дані')
        ax7.plot(x_cleaned, best_model['predictions'], 'g-', linewidth=2, label='Модель')
        ax7.plot(x_forecast, forecast, 'r--', linewidth=2, label='Прогноз')
        ax7.axvline(x=len(cleaned_data), color='orange', linestyle=':', linewidth=2, label='Межа')
        ax7.set_title('Екстраполяція (прогноз)', fontweight='bold')
        ax7.set_xlabel('Індекс')
        ax7.set_ylabel('Значення')
        ax7.legend()
        ax7.grid(True, alpha=0.3)

        # 8. Метрики якості
        ax8 = plt.subplot(3, 3, 8)
        ax8.axis('off')
        metrics_text = f"""
МЕТРИКИ ЯКОСТІ

Оптимальна модель: Поліном {best_model['degree']}-го порядку

R² (коеф. детермінації): {best_model['r2']:.6f}
MAE (середня абс. похибка): {best_model['mae']:.4f}
RMSE (корінь з середньокв.): {best_model['rmse']:.4f}

Розмір вибірки: {len(cleaned_data)}
Виявлено аномалій: {np.sum(anomalies)}
Очищено: {np.sum(anomalies)}

Прогноз на: {len(forecast)} точок
        """
        ax8.text(0.1, 0.5, metrics_text, fontsize=11, verticalalignment='center',
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 9. Розподіл залишків
        ax9 = plt.subplot(3, 3, 9)
        ax9.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        ax9.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax9.set_title('Розподіл залишків', fontweight='bold')
        ax9.set_xlabel('Залишок')
        ax9.set_ylabel('Частота')
        ax9.grid(True, alpha=0.3)

        plt.tight_layout()
        filename = f'lab2_results_{self.data_source}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\nГрафіки збережено: {filename}")
        plt.close()

    #Головний процес

    def run_analysis(self):
        """Головний процес аналізу"""
        print("ЛАБОРАТОРНА РОБОТА №2")
        print("Статистичне навчання за Big Data Time Series")

        # 1. Вибір джерела даних
        source = self.get_data_source()

        if source == '1':
            data = self.parse_currency_data()
        else:
            data = self.synthesize_data()

        if data is None:
            print("\nПомилка: не вдалося отримати дані!")
            return

        # 2. Додавання аномалій (тільки для синтезованих даних)
        if source == '2':
            print("\nДОДАВАННЯ АНОМАЛІЙ")
            data, true_anomaly_indices = self.add_anomalies(data, anomaly_rate=0.05)

        # 3. Статистика оригінальних даних
        print("\nСТАТИСТИЧНІ ХАРАКТЕРИСТИКИ")
        stats_original = self.calculate_statistics(data, "Оригінальні дані")
        self.print_statistics(stats_original)

        # 4. Очищення від аномалій
        cleaned_data, anomalies = self.clean_anomalies(data, method='median')

        # 5. Статистика очищених даних
        stats_cleaned = self.calculate_statistics(cleaned_data, "Очищені дані")
        self.print_statistics(stats_cleaned)

        # 6. Оптимізація моделі
        best_model, all_models = self.optimize_model(cleaned_data, max_degree=5)

        # 7. Екстраполяція
        print("\nЕКСТРАПОЛЯЦІЯ (ПРОГНОЗУВАННЯ)")
        x_forecast, forecast = self.extrapolate(best_model, len(cleaned_data), extrapolate_ratio=0.5)

        # 8. Візуалізація
        print("\nВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ")
        self.visualize_results(data, cleaned_data, anomalies, best_model,
                             all_models, x_forecast, forecast)

        # 9. Виведення підсумкової інформації
        print("\nПІДСУМКОВІ РЕЗУЛЬТАТИ")
        print(f"\nДжерело даних: {self.data_source}")
        print(f"Виявлено аномалій: {np.sum(anomalies)} ({np.sum(anomalies)/len(data)*100:.2f}%)")
        print(f"Оптимальна модель: Поліном {best_model['degree']}-го порядку")
        print(f"  R² = {best_model['r2']:.6f}")
        print(f"  MAE = {best_model['mae']:.4f}")
        print(f"  RMSE = {best_model['rmse']:.4f}")
        print(f"Прогноз: {len(forecast)} точок")

        print("\nАНАЛІЗ ЗАВЕРШЕНО УСПІШНО!")
        print("\nЗгенерований файл:")
        print(f"  - lab2_results_{self.data_source}.png (графіки)")


def main():
    """Головна функція"""
    analyzer = TimeSeriesAnalyzer()
    analyzer.run_analysis()


if __name__ == "__main__":
    main()