CONFIRMED_PATH = "../COVID-19/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_global.csv"
DEATHS_PATH = "../COVID-19/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_deaths_global.csv"
RECOVERED_PATH = "../COVID-19/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_recovered_global.csv"

PATHS = [CONFIRMED_PATH, DEATHS_PATH, RECOVERED_PATH]
COUNTRIES = ['Korea, South', 'China', 'US', 'Italy', 'Germany', 'Spain']
CUTOFF_DATE = "4/12/20" # Missing Jan 19th, 20th, 21th
VAL_DATE = "5/12/20" # 30 days after cutoff_date, to assess prediction accuracy