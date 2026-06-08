# -*- coding: utf-8 -*-
'''
 # @ Author: Lyuhong
 # @ Create Time: 2024-02-23 09:22:51
 # @ Modified by: Lyuhong
 # @ Modified time: 2024-05-16 09:22:59
 # @ Description: # -*- coding: utf-8 -*-
 '''
import logging 
import sys
sys.path.append('/home/lambda/lyuhong/auto_data')
sys.path.append('/home/lambda/lyuhong/lambda')
from abc import ABC, abstractmethod
import argparse
#from auto_data.connection_pool import select_sql, write_sql, execute_sql
from auto_data.const import *
from auto_data.utils import IoHelper, TimeHelper, MysqlHelper, DataHelper, get_namespace_attr
from database.utils import *
from datetime import datetime, timedelta
from lmd_model.dataloader import PowerDataloader
from lmd_model.dataset import Dataset
from lmd_model.helper import FeatureMaker,PowerHelper
from optuna.storages import RDBStorage
import for_optuna as foa
from os.path import join
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score,explained_variance_score
from typing import Union, Dict, List
import calculation_24_jq as jieqi
import datetime
import numpy as np
import optuna
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1" 
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["VECLIB_MAXIMUM_THREADS"] = "1" 
os.environ["NUMEXPR_NUM_THREADS"] = "1" 
import pandas as pd
import warnings
from lmd_model.dataloader import Dataloader
import lightgbm as lgb
import timeseries_feature_engineering as tfe

warnings.filterwarnings("ignore")
warnings.filterwarnings('ignore', category=UserWarning, module='lightgbm')
logger = logging.getLogger("LYLogger")
log_file_path = 'Lyuhong_main.log'
log_level = logging.INFO
logger.setLevel(log_level)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d - %(funcName)s] - %(message)s')
# 创建并设置文件处理器
fileHandler = logging.FileHandler(log_file_path, mode='a')
fileHandler.setLevel(log_level)
fileHandler.setFormatter(formatter)
logger.addHandler(fileHandler)
logger.debug('This is a debug message')

def ensure_directory_exists(file_path):
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        
class LongtermXGBDataloader(Dataloader):
    def __init__(self, mode: str, X_columns: List[str], Y_columns: List[str], region: str, forecast_type: int, file_path: str):
        '''
        初始化中将相关参数设置为属性
        '''
        self.mode = mode
        self.X_columns = X_columns
        self.Y_columns = Y_columns
        self.forecast_type = forecast_type
        self.file_path = file_path
        self.region = region
        #self.query_date = query_datetime[0:10]
        
    @staticmethod
    def process_allcondition_power_data(query_datetime, forecast_type, forecast_target, region, n_day, limitation_handler=None):
        query_date = query_datetime[0:10]
        if forecast_target == 2:
            power_start_date = TimeHelper.date_shift(query_date, -n_day)
            power_end_date = TimeHelper.date_shift(query_date, -1)
            print(f"提取{query_datetime}前一天到前{n_day}天的实际功率数据")
        # 日前功率取查询后1天,不考虑山西公布D-5的情况
        elif forecast_target == 1:
            power_start_date = TimeHelper.date_shift(query_date, -n_day + 2)
            power_end_date = TimeHelper.date_shift(query_date, 1)
            print(f"提取{query_datetime}第二天到前{n_day-2}天的日前功率数据")
        else:
            raise ValueError('forecast_target参数错误')
        power_df = Dataset.get_power_combine(region, forecast_type, forecast_target, query_datetime,
                                                    power_start_date, power_end_date)
        print(f'功率数据获取完成')
        if limitation_handler:
            power_df = limitation_handler(power_df=power_df, power_start_date=power_start_date, power_end_date=power_end_date, forecast_type=forecast_type, forecast_target=forecast_target, region=region)
        return power_df
    
    @staticmethod
    def process_allcondition_weather_forecast_data(query_datetime, pred_end_date, forecast_type, weather_file, region, n_day):
        query_date = query_datetime[0:10]
        # 天气数据标的日期起止，考虑训练集
        weather_start_date = TimeHelper.date_shift(query_date, -n_day)
        weather_end_date = pred_end_date
        if forecast_type == 1:
            field = '风电'
        if forecast_type == 2:
            field = '光伏'
        weather_config_df = pd.read_excel(f"{BASE_DIR}/数据文件/新能源数据/{weather_file}.xlsx", sheet_name=field)
        X_columns = list(weather_config_df['x_name'])
        # 不同类型天气的日期区间
        hres_max = np.max(weather_config_df.loc[weather_config_df['pred_type'] == 'hres', 'd_n_max'])
        ens_max = np.max(weather_config_df.loc[weather_config_df['pred_type'] == 'ens', 'd_n_max'])
        hres_min = np.max(weather_config_df.loc[weather_config_df['pred_type'] == 'hres', 'd_n_min'])
        ens_min = np.max(weather_config_df.loc[weather_config_df['pred_type'] == 'ens', 'd_n_min'])
        # 判断是否使用era5数据
        len_era5 = len(weather_config_df.loc[weather_config_df['pred_type'] == 'era5_dwd', :])
        if len_era5 > 0:
            era5_max = np.max(weather_config_df.loc[weather_config_df['pred_type'] == 'era5_dwd', 'd_n_max'])
            era5_min = np.max(weather_config_df.loc[weather_config_df['pred_type'] == 'era5_dwd', 'd_n_min'])
        # 天气判断
        weather_hres_df = Dataset.get_weather_combine(region=region, query_datetime=query_datetime,
                                                        weather_start_date=weather_start_date,
                                                        weather_end_date=TimeHelper.date_shift(query_date,
                                                                                                int(hres_max)),
                                                        weather_config_df=weather_config_df.loc[
                                                                        weather_config_df['pred_type'] == 'hres',
                                                                        :],
                                                        inter_type="inter")
        weather_ens_df = Dataset.get_weather_combine(region=region, query_datetime=query_datetime,
                                                        #weather_start_date=TimeHelper.date_shift(query_date,
                                                                                                #int(ens_min)),
                                                        weather_start_date=weather_start_date,
                                                        #weather_end_date=TimeHelper.date_shift(query_date,
                                                        #                                    int(ens_max)),
                                                        weather_end_date=TimeHelper.date_shift(query_date,15),
                                                        weather_config_df=weather_config_df.loc[
                                                                        weather_config_df['pred_type'] == 'ens', :],
                                                        inter_type="inter")
        weather_ens_df.to_csv('weather_ens_df.csv', index=False)
        if len_era5 > 0:
            weather_era5_df = Dataset.get_weather_combine(region=region, query_datetime=query_datetime,
                                                            weather_start_date=TimeHelper.date_shift(query_date,
                                                                                                    int(era5_min)),
                                                            weather_end_date=TimeHelper.date_shift(query_date,
                                                                                                    int(era5_max)),
                                                            weather_config_df=weather_config_df.loc[
                                                                            weather_config_df[
                                                                                'source'] == 'era5_dwd',
                                                                            :],
                                                            inter_type="inter")
            weather_df = pd.concat([weather_hres_df, weather_ens_df, weather_era5_df], ignore_index=True)
        if len_era5 < 1:
            weather_df = pd.concat([weather_hres_df, weather_ens_df], ignore_index=True)
        # 天气数据窄表转宽表
        weather_df.to_csv('weather_10days_df.csv', index=False)
        weather_df = PowerDataloader.melt_weather(weather_df)
        print(f'天气数据获取完成')
        return weather_df
    
    @staticmethod
    def get_data(query_datetime: str, pred_n_start: str, pred_n_end: str, forecast_type: int, forecast_target:str, region: str, n_day: int, weather_file: str):
        """
        query_datetime = self.query_datetime if query_datetime is None else query_datetime
        pred_n_start = self.pred_n_start if pred_n_start is None else pred_n_start
        pred_n_end = self.pred_n_end if pred_n_end is None else pred_n_end
        forecast_type = self.forecast_type if forecast_type is None else forecast_type
        forecast_target = self.forecast_target if forecast_target is None else forecast_target
        region = self.region if region is None else region
        n_day = self.n_day if n_day is None else n_day
        weather_file = self.weather_file if weather_file is None else weather_file
        """
        pred_start_date = TimeHelper.date_shift(query_datetime[0:10], pred_n_start)
        pred_end_date = TimeHelper.date_shift(query_datetime[0:10], pred_n_end)
        query_date = query_datetime[0:10]
        if forecast_type == 1:
            field = '风电'
        if forecast_type == 2:
            field = '光伏'
        # 获取公布功率
        if forecast_target == 1:
            forecast_target_name = '日前'
        if forecast_target == 2:
            forecast_target_name = '实际'
        Y_columns = f"{region}_{field}_{forecast_target_name}_功率"
        # 功率数据标的日期起止，考虑训练集，区分日前与实时
        # 实际功率取查询前1天
        if (region in '暂不设置') & (forecast_target == 2): #山西字符串将来应该写成限电省份的列表，这里先写死
            power_df = LongtermXGBDataloader.process_allcondition_power_data(query_datetime=query_datetime,
                                                       forecast_type=forecast_type, forecast_target=forecast_target,
                                                       region=region, n_day=n_day,
                                                       limitation_handler=shanxi_power_limitation)
        else:
            power_df = LongtermXGBDataloader.process_allcondition_power_data(query_datetime=query_datetime,
                                                       forecast_type=forecast_type, forecast_target=forecast_target,
                                                       region=region, n_day=n_day)
        # 获取天气
        power_df.to_csv('power_df_tendays.csv', index=False)
        weather_df = LongtermXGBDataloader.process_allcondition_weather_forecast_data(query_datetime=query_datetime, pred_end_date=pred_end_date, forecast_type=forecast_type, weather_file=weather_file, region=region, n_day=n_day)
        # 仅用D-1的hres天气训练
        #weather_1_df = weather_df.loc[(weather_df['d_n'] <= 10) & (weather_df['pred_type'] == 'hres')].copy()
        weather_1_df = weather_df.loc[weather_df['d_n'] <= pred_n_end].copy()
        query_date = query_datetime[0:10]
        if forecast_target == 1:
            train_end_date = TimeHelper.date_shift(query_date, 1)
        if forecast_target == 2:
            train_end_date = TimeHelper.date_shift(query_date, -1)
        # 训练集取标的日期之前的数据,长期预测的日期截断选info_date还是forecast_date还需要商榷
        # 长期预测的日期截断选forecast_date，因为我们需要forecast日期的完整的d_n=10的数据
        input_df = weather_1_df.loc[weather_1_df['forecast_date'] <= train_end_date, :]
        input_df.to_csv('input_df_tendays.csv', index=False)
        #将不同天气源的数据整合为一列
        input_df = rename_all_resouces(input_df)
        input_df.to_csv('input_merge_df_tendays.csv', index=False)    
        # 拼接功率
        # 功率数据是实时数据，因此在数据最后几行会缺少d_n=(2,10)的数据
        train_df = pd.merge(left=input_df, right=power_df, how='inner', on=['info_date', 'time_24'])
        train_df.to_csv('train_df_tendays.csv', index=False)
        return train_df
    
    @staticmethod
    def prepare_all_data(query_datetime: str, pred_start_date: str, pred_end_date: str, pred_n_end: int, forecast_type: int, forecast_target: str, region: str, n_day: int, weather_file: str, file_path: str, load_if_exist: bool = True):
        '''
        特征工程接口,获取到get_data的结果做特征。也可以直接完成取数和特征工程。
        '''
        if os.path.exists(file_path) and load_if_exist:
        # 如果文件存在，读取文件
            print(f"we will read train_df from {file_path}")
            train_df = pd.read_csv(file_path)
        else:
            print(f"we will get train_df from LongtermRollingDataloader")
            pred_n_start, pred_n_end = 1, pred_n_end
            train_df = LongtermXGBDataloader.get_data(
                query_datetime=query_datetime, 
                pred_n_start=pred_n_start,
                pred_n_end=pred_n_end,
                forecast_type=forecast_type,
                forecast_target=forecast_target,
                region=region,
                n_day=n_day,
                weather_file=weather_file
            ) 
        df_sorted = train_df.sort_values(by=['forecast_date', 'info_date', 'd_n'])
        # 重置索引，丢弃旧的索引
        train_df = df_sorted.reset_index(drop=True)
        # 删除所有值均为NaN的列
        train_df = train_df.dropna(axis=1, how='all')
        # 将清理后的数据保存到CSV文件
        ensure_directory_exists(file_path)
        train_df.to_csv(file_path, index=False)
            
        #添加24节气one hot 变量
        train_df = jieqi.jieqi_one_hot(train_df)
                
        def convert_time_to_cossin(df):
            # 确保 'info_date' 列是日期时间类型
            df['info_date'] = pd.to_datetime(df['info_date'], errors='coerce')
            
            # 计算正弦和余弦值
            df['sin_hour'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['cos_hour'] = np.cos(2 * np.pi * df['hour'] / 24)
            df['sin_day_of_year'] = np.sin(2 * np.pi * df['info_date'].dt.day_of_year / 365)
            df['cos_day_of_year'] = np.cos(2 * np.pi * df['info_date'].dt.day_of_year / 365)
            return df
        
        train_df['hour'] = pd.to_datetime(train_df['time_24']).dt.hour
        train_df = convert_time_to_cossin(train_df)
        train_df = FeatureMaker.feature_cube(train_df)
        train_df = train_df.drop(columns=['time_24'])
        return train_df
    
    @staticmethod
    def prepare_data(end_date: str, start_date: str, train_df: pd.DataFrame, train_drop_columns: List, d_n=None, if_test=False,you_can_really_get_data=False):
        # 保存原始列名    
        original_columns = set(train_df.columns)
        # 剔除全列为缺失值的列
        train_df = train_df.dropna(axis=1, how='all')
        # 获取剔除后的列名
        remaining_columns = set(train_df.columns)
        # 确定被剔除的列名
        removed_columns = original_columns - remaining_columns
        # 打印被剔除的列名
        if len(removed_columns) > 0:
            print("在prepare_data开始阶段被剔除的特征:", removed_columns)
            
        end_date,start_date = pd.to_datetime(end_date),pd.to_datetime(start_date)
        if end_date > start_date:
            raise ValueError(f"end_date {end_date} should be less than start_date {start_date}")
        
        train_df['forecast_date'] = pd.to_datetime(train_df['forecast_date'])
        train_df['info_date'] = pd.to_datetime(train_df['info_date'])
        you_can_really_get_data = pd.to_datetime(you_can_really_get_data) 
        # 假设start_date=1020，train_start_date=1030，test_days=10，drift_day=1，那么forecast_date= 1110， you_can_really_get_data=train_start_date + pd.Timedelta(days=test_days)=1109,并且是info_date=1109的数据
        # 你真正能获取到的功率数据就是到1109为止
        # 这里的start_date是从1030开始往回数的，最大到1109.
        df = train_df.loc[(train_df['forecast_date'] >= end_date) & (train_df['forecast_date'] <= start_date), :].copy()
        # 理论上即使forecast_date= 1110，你仍然可以获取1110-1120天的气象数据，但因为你无法获取实际功率数据，并且在训练集里气象数据和实际功率数据必须一一对应，所以需要在info_date=1109进行切分
        df = df.loc[(df['info_date'] <= you_can_really_get_data), :].copy()
        print(f"you_can_really_get_data info_date is before or equal {you_can_really_get_data}, now your latest info_date is {df['info_date'].max()}, forecast_date is {df['forecast_date'].max()}")

        if you_can_really_get_data is not False and if_test is True:
            # 因为d_n数据会和power数据绑定。即使forecast_date写死，仍然不保险。为了防止forecast_date=0101，
            # 可你仍然取到了info_date=0110的power数据
            print("before cut info_date,the last ten days are:")
            last_date = df['forecast_date'].max()
            last_10_days = [last_date - pd.Timedelta(days=i) for i in range(10)]
            df_last_10_days = df[df['forecast_date'].isin(last_10_days)]
            beforecut_last_days = {}  # Store dates where d_n values are anomalous
            expected_dns = list(range(1, 11))
            # Group by 'forecast_date' and check the unique 'd_n' values within each group
            for forecast_date, group in df_last_10_days.groupby('forecast_date'):
                dns = group['d_n'].unique().tolist()  # Unique d_n values for the date
                if set(dns) != set(expected_dns):
                    # Store the forecast_date and the unique d_n values found
                    beforecut_last_days[forecast_date] = dns
            print(f"D_n beforecut in the last 10 days: {beforecut_last_days}")
            
            df = df.loc[(df['info_date'] <= you_can_really_get_data), :].copy()
            
            
            last_date = df['forecast_date'].max()
            last_10_days = [last_date - pd.Timedelta(days=i) for i in range(10)]
            df_last_10_days = df[df['forecast_date'].isin(last_10_days)]
            anomalies_last_days = {}  # Store dates where d_n values are anomalous
            expected_dns = list(range(1, 11))
            # Group by 'forecast_date' and check the unique 'd_n' values within each group
            for forecast_date, group in df_last_10_days.groupby('forecast_date'):
                dns = group['d_n'].unique().tolist()  # Unique d_n values for the date
                if set(dns) != set(expected_dns):
                    # Store the forecast_date and the unique d_n values found
                    anomalies_last_days[forecast_date] = dns
            print(f"D_n anomalies in the last 10 days: {anomalies_last_days}")

        if isinstance(d_n, int):
            print(f"detected d_n is {d_n}, we will prepare data only contains d_n={d_n}")
            df = df.loc[df['d_n'] == d_n, :]
        elif d_n == 'overlap_10':
            print(f"detected d_n is {d_n}, we will prepare data only contains d_n=10")
            df = df.loc[df['d_n'] == 10, :]
        elif d_n == 'mean':
            print(f"detected d_n is {d_n}, we will prepare data contains all d_n") 
        elif d_n == 'overlap':
            print(f"detected d_n is {d_n}, we will prepare data contains all d_n") 
        else:
            print(f"detected d_n is {d_n}, nothing happened")
                          
        df = tfe.clean_dataframe(df)
        # 剔除y为缺失值的行
        df = df.dropna(subset=['y'])
        # 找出 df 中存在的列
        existing_columns = df.columns.tolist()
        # 过滤掉不存在的列
        columns_to_drop = [col for col in train_drop_columns if col in existing_columns]
        x = np.array(df.drop(columns=columns_to_drop, errors='ignore'))
        y = np.array(df['y'])
        return df,x,y    
    
    @staticmethod
    def prepare_predict_data(forecast_date,forecast_type,weather_file,region,forecast_target,local_path,train_drop_columns: List, pred_n_end):
        forecast_date = pd.to_datetime(forecast_date)
        n_day = 600
        # 获取天气,n_day目前设定为250天，是为了后续的特征工程的准备。如果报错输出feature不匹配的问题，可以增加n_day的天数
        weather_df = LongtermXGBDataloader.process_allcondition_weather_forecast_data(query_datetime=str(forecast_date), pred_end_date=str(forecast_date), forecast_type=forecast_type, weather_file=weather_file, region=region, n_day=n_day)
        # 目前没有考虑限电措施
        power_df = LongtermXGBDataloader.process_allcondition_power_data(query_datetime=str(forecast_date),
                                            forecast_type=forecast_type, forecast_target=forecast_target,
                                            region=region, n_day=n_day)
        power_df['info_date'] = pd.to_datetime(power_df['info_date'])
        # forecast_date=0101时，我只能获取info_date=1231的实际功率数据
        power_df.loc[power_df['info_date'] >= forecast_date, 'y'] = np.nan

        # 使用D1 到 D10 的hres天气训练
        print(f"our pred_n_end is {pred_n_end}, and our unique d_n in weather_df is {weather_df['d_n'].unique()}")
        weather_10_df = weather_df.loc[weather_df['d_n'] <= pred_n_end].copy()
        print(f"after cut, our unique d_n in weather_10_df is {weather_10_df['d_n'].unique()}")
        weather_10_df['forecast_date'] = pd.to_datetime(weather_10_df['forecast_date'])
        #weather_10_df = weather_10_df.loc[weather_10_df['forecast_date'] == forecast_date].copy()
        weather_10_df['info_date'] = pd.to_datetime(weather_10_df['info_date'])
        weather_10_df.to_csv('weather_10days_xxxxxxxxxxxxxxxxxxxxxdf.csv', index=False)
        predict_df = rename_all_resouces(weather_10_df)
        print(f"after rename_all_resouces, our unique d_n in predict_df is {predict_df['d_n'].unique()}")
        # 假设info_date列已转换为日期时间格式
        predict_df['info_date'] = pd.to_datetime(predict_df['info_date'])
        predict_df['forecast_date'] = pd.to_datetime(predict_df['forecast_date'])
        # 剔除info_date列中包含NaT的行
        predict_df = predict_df.dropna(subset=['forecast_date'])
        predict_df = predict_df.dropna(subset=['info_date'])
        #剔除全列为缺失值的列
        predict_df = predict_df.dropna(axis=1, how='all')
        #剔除整行为缺失值的行
        predict_df = predict_df.dropna(axis=0, how='all')
        predict_df = predict_df.reset_index(drop=True)
        allPredict_df = pd.merge(left=predict_df, right=power_df, how='outer', on=['info_date', 'time_24'])
        print(f"allPredict_df的末尾5个forecast date日期")
        print(allPredict_df['forecast_date'].tail(5))
        allPredict_df = add_time_cube_features(allPredict_df)
        print(f"after add_time_cube_features, our unique d_n in allPredict_df is {allPredict_df['d_n'].unique()}")
        formatted_date = forecast_date.strftime('%Y-%m-%d')
        name = f"{region}_{forecast_type}_{forecast_target}_{formatted_date}"
        predict_df_path = f"{local_path}/{name}_allPredict_df.csv"
        #allPredict_df.to_csv(f"{predict_df_path}", index=False) 
        existing_columns = allPredict_df.columns.tolist()
        # 过滤掉不存在的列
        columns_to_drop = [col for col in train_drop_columns if col in existing_columns]
        x = np.array(allPredict_df.drop(columns=columns_to_drop, errors='ignore'))
        return allPredict_df,x,
        
    

    def compute_days(self, query_datetime: str, pred_start_date: str, pred_end_date: str):
        '''
        interval_day:表示预测日到交易窗口开始中间的间隔日 1号做2号的交易 interval_day=0,中间没有间隔。1号做3号及以后的交易 interval_day=1,中间间隔了2号一天
        output_day:交易窗口的长度 2~5号的交易期 output_day=4 一共有四天可以做交易
        '''
        output_day = (TimeHelper.str_to_datetime(pred_end_date) - \
                      TimeHelper.str_to_datetime(pred_start_date)).days + 1
        interval_day = (TimeHelper.str_to_datetime(pred_start_date) - \
                        TimeHelper.str_to_datetime(query_datetime)).days - 1
        return interval_day, output_day

    @abstractmethod
    def get_spec(self):
        '''
        打印注释
        return：返回可以获取的所有的 X 和 Y, {"X_columns":["平均风速",...], "Y_columns":["ahead_real_spread", ...]}
        '''
        pass


class LongtermAlgorithm():
    def __init__(self,train_df,forecast_type,name,train_start_date,local_path,pre_end_date=None,pre_start_date=None,storage_name="20240229_lightGBM",train_drop_columns=None, test_days=None, weather_file=None, region=None,forecast_target=None,drift_day=None,d_n=None,pred_n_end=None):
        self.train_df = train_df
        self.forecast_type = forecast_type
        self.forecast_target = forecast_target
        self.name = name
        self.test_days = test_days
        self.local_path = local_path
        self.weather_file = weather_file
        self.region = region
        self.drift_day = drift_day
        self.d_n = d_n
        
        # 确保目录存在
        if not os.path.exists(self.local_path):
            os.makedirs(self.local_path)
        logger.info(f"we will save our data in {self.local_path}, if you want to change it, please change it in class LongtermAlgorithm")
        self.dataloader = LongtermXGBDataloader
        self.train_start_date = pd.to_datetime(train_start_date)
        self.test_end_date = train_start_date + pd.Timedelta(days=1)
        self.test_start_date = train_start_date + pd.Timedelta(days=test_days)
        if pre_end_date is None:
            self.pre_end_date = self.test_start_date + pd.Timedelta(days=1)
        else:
            self.pre_end_date = pd.to_datetime(pre_end_date)
        if pre_start_date is None:
            self.pre_start_date = self.test_start_date + pd.Timedelta(days=5)
        else:
            self.pre_start_date = pd.to_datetime(pre_start_date)
        self.pred_n_end = pred_n_end
        self.train_drop_columns = train_drop_columns
        self.storage_name = f'sqlite:///{self.name}_{storage_name}_longterm.db'
        self.alg_name = f"律闳_{self.region}风后d{self.pred_n_end}{self.d_n}" 
        print(f"our alg_name is {self.alg_name}")
        logger.info(f"our {name} tuning will based on storage is {self.storage_name}")
        logger.info(f"our {name} training will drop {self.train_drop_columns}")
            
    def tuning(self):
        """
        """          
        def save_best_model(study, trial):
            if study.best_trial.number == trial.number:
                study.set_user_attr("best_model", trial.user_attrs["model"])
                study.set_user_attr("best_feature_names", trial.user_attrs["feature_names"])

        def early_stopping(stopping_rounds, start_trial=50):
            def callback(study, trial):
                # 只有当试验次数超过 start_trial 次时，才考虑启动早停机制
                if trial.number > start_trial:
                    if study.best_trial.number + stopping_rounds < trial.number:
                        logger.info(f"{self.name}_{self.train_start_date} 早停机制启动，试验次数：{trial.number}")
                        study.set_user_attr("best_model", study.best_trial.user_attrs["model"])
                        study.set_user_attr("best_feature_names", study.best_trial.user_attrs["feature_names"])
                        study.stop()
            return callback
        # 设定早停回调函数
        stopping_callback = early_stopping(stopping_rounds=30)
        storage = RDBStorage(self.storage_name)
        study_name = f"{self.name}_{self.train_start_date}"
        logger.info(f"our {self.name} tuning will based on storage is {self.storage_name}, study_name is {study_name}")
        study = foa.load_pastStudy_params(end_date=self.train_start_date, storage=storage, study_name=study_name, direction='minimize')
        # 构建研究对象
        # 检测数据集在时间上的连续性，并清理数据集，因为我们之后会用到的时间滞后特征是以数据集的index为轴进行计算的，所以这一步很重要
        self.train_df = tfe.verify_data_continuity_and_clean(old_df=self.train_df,how_much_dn=self.pred_n_end,how_much_hour=24)
        # 使用多个回调函数
        study.optimize(
            lambda trial: self.objective(trial),
            n_trials=10000,
            callbacks=[stopping_callback]
        )
        # 获取最佳模型和特征名称
        best_model = study.user_attrs.get("best_model")
        best_feature_names = study.user_attrs.get("best_feature_names")
        dict_result = {'model':best_model,'feature_names':best_feature_names}
        logger.debug(f"tuning_xgb for {self.name}_{self.train_start_date} has completed, best feature names is {best_feature_names}")
        logger.info(f"best params are {study.best_params}")
        return dict_result
    
    def objective(self, trial, fix_output=False):
            """
            功能：lightGBM调参目标函数
            输出：model,使用的变量名,测试集的mae均值
            """
            print(f"Now is {datetime.datetime.now()}, we are going to find the best params for {self.name}_{self.train_start_date}, and make feature selection")
            # xgboost相关参数
            # xgb_params = {
            #     'max_depth': trial.suggest_int('max_depth', 1, 100),
            #     'learning_rate': trial.suggest_float('learning_rate', 0.01, 1.0, step=0.02),
            #     'n_estimators': trial.suggest_int('n_estimators', 10, 1000, step=10),
            #     'min_child_weight': trial.suggest_uniform('min_child_weight', 0.8, 10),
            #     'gamma': trial.suggest_float('gamma', 0.01, 1.0, step=0.02),
            #     'subsample': trial.suggest_float('subsample', 0.01, 1.0, step=0.02),
            #     'colsample_bytree': trial.suggest_float('colsample_bytree', 0.01, 1.0, step=0.02),
            #     'reg_alpha': trial.suggest_float('reg_alpha', 0.01, 1.0, step=0.02),
            #     'reg_lambda': trial.suggest_float('reg_lambda', 0.01, 1.0, step=0.02),
            #     'n_jobs': trial.suggest_int('n_jobs', 1, 1),
            # }
            lgb_params = {
                'max_depth': trial.suggest_int('max_depth', 1, 60),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.4, step=0.02),
                # 训练阶段，无验证集的模型的训练最大轮次将使用超参数，有验证集的模型的训练最大轮次设置为1000。
                'num_iterations': trial.suggest_int('num_iterations', 200, 500, step=50),
                'verbose': -1,
                'min_child_samples': trial.suggest_int('min_child_samples', 20, 100),
                'min_split_gain': trial.suggest_float('gamma', 0.01, 1.0, step=0.02),
                'bagging_fraction': trial.suggest_float('subsample', 0.4, 1.0, step=0.05),  # Notice the range starts from 0.4
                'bagging_freq': trial.suggest_int('bagging_freq', 5, 10),  # Notice the range starts from 5
                'feature_fraction': trial.suggest_float('colsample_bytree', 0.4, 1.0, step=0.05),
                'lambda_l1': trial.suggest_float('reg_alpha', 0.01, 1.0, step=0.02),
                'lambda_l2': trial.suggest_float('reg_lambda', 0.01, 1.0, step=0.02),
                'num_threads': 1,
                'objective': trial.suggest_categorical('objective', ['regression', 'regression_l1','huber', 'fair']),
                #'metric': trial.suggest_categorical('metric', ['rmse', 'mae', 'mse', 'mape']),
                'metric': ['rmse', 'mae', 'mse', 'mape'],
                'boosting_type': trial.suggest_categorical('boosting_type', ['gbdt', 'dart', 'goss','rf']), 
                'num_leaves': trial.suggest_int('num_leaves', 20, 150, step=5), 
            }
                       
            if lgb_params['objective'] == 'huber':
                lgb_params['alpha'] = trial.suggest_float('alpha', 0.1, 2, step=0.1)
            if lgb_params['objective'] == 'fair':
                lgb_params['fair_c'] = trial.suggest_float('fair_c', 0.1, 2, step=0.1)                    
            
            if 2 ** lgb_params['max_depth'] < lgb_params['num_leaves']:
                lgb_params['num_leaves'] = 2 ** lgb_params['max_depth']
            if lgb_params['boosting_type'] == 'goss':
                del lgb_params['bagging_fraction']
                del lgb_params['bagging_freq']
                # 为 top_rate 提供一个合理的范围，留出足够的空间给 other_rate
                lgb_params['top_rate'] = trial.suggest_float('top_rate', 0.05, 0.5, step=0.05)
                # 为 other_rate 提供一个独立的范围，确保 top_rate 和 other_rate 的和小于 1
                lgb_params['other_rate'] = trial.suggest_float('other_rate', 0.05, 0.5, step=0.05)
                if lgb_params['other_rate'] + lgb_params['top_rate'] >= 1:
                    lgb_params['other_rate'] = 1 - lgb_params['top_rate']
            if lgb_params['boosting_type'] == 'dart':
                lgb_params['drop_rate'] = trial.suggest_float('drop_rate', 0.1, 0.5, step=0.1)
                lgb_params['skip_drop'] = trial.suggest_float('skip_drop', 0.1, 0.5, step=0.1)
                lgb_params['max_drop'] = trial.suggest_int('max_drop', 10, 50)             
            
            cube = trial.suggest_categorical('cube', [True, False])
            period_length = trial.suggest_int('period_length', 3, 9)
            train_days = trial.suggest_int('train_days', 100, 300, step=10)
            # 未来需要算一个预测阶段所需要的最短数据长度，train_days + (period_length*10) + (28*max(twentyeight_rolling_days)) + 100
            # rolling_days为一个[]，rolling_days = [int,int,int]
            one_rolling_days = [trial.suggest_int('one_rolling_daysA', 1, 13),trial.suggest_int('one_rolling_daysB', 1, 13),trial.suggest_int('one_rolling_daysC', 1, 13)]
            # method为一个dict，method = {'mean':bool,bool,bool,'std':bool,bool,bool}
            one_method = {'mean': [
                                trial.suggest_categorical('one_mean_0', [True, False]),
                                trial.suggest_categorical('one_mean_1', [True, False]),
                                trial.suggest_categorical('one_mean_2', [True, False])
                            ],
                            'std': [
                                trial.suggest_categorical('one_std_0', [True, False]),
                                trial.suggest_categorical('one_std_1', [True, False]),
                                trial.suggest_categorical('one_std_2', [True, False])
                            ]}
            seven_rolling_days = [trial.suggest_int('seven_rolling_daysA', 1, 13),trial.suggest_int('seven_rolling_daysB', 1, 13),trial.suggest_int('seven_rolling_daysC', 1, 13)]
            seven_method = {'mean': [
                                trial.suggest_categorical('seven_mean_0', [True, False]),
                                trial.suggest_categorical('seven_mean_1', [True, False]),
                                trial.suggest_categorical('seven_mean_2', [True, False])
                            ],
                            'std': [
                                trial.suggest_categorical('seven_std_0', [True, False]),
                                trial.suggest_categorical('seven_std_1', [True, False]),
                                trial.suggest_categorical('seven_std_2', [True, False])
                            ]}
            twentyeight_rolling_days = [trial.suggest_int('twentyeight_rolling_daysA', 1, 13),trial.suggest_int('twentyeight_rolling_daysB', 1, 13),trial.suggest_int('twentyeight_rolling_daysC', 1, 13)]
            twentyeight_method = {'mean': [
                                trial.suggest_categorical('twentyeight_mean_0', [True, False]),
                                trial.suggest_categorical('twentyeight_mean_1', [True, False]),
                                trial.suggest_categorical('twentyeight_mean_2', [True, False])
                            ],
                            'std': [
                                trial.suggest_categorical('twentyeight_std_0', [True, False]),
                                trial.suggest_categorical('twentyeight_std_1', [True, False]),
                                trial.suggest_categorical('twentyeight_std_2', [True, False])
                            ]}
            
            max_rollingHour_lag = trial.suggest_int('max_rollingHour_lag', 1, 13)
            max_rollingDn_lag = trial.suggest_int('max_rollingDn_lag', 1, 13)
            max_rollingForecastday_lag = trial.suggest_int('max_rollingForecastday_lag', 1, 13)
            max_Hour_lag = trial.suggest_int('max_Hour_lag', 1, 13)
            max_Dn_lag = trial.suggest_int('max_Dn_lag', 1, 13)
            max_Forecastday_lag = trial.suggest_int('max_Forecastday_lag', 1, 13)
            power_mean_lag = trial.suggest_categorical('power_mean_lag', [False,1,2,3,4,5,6,7,8,9,10])
            power_std_lag = trial.suggest_categorical('power_std_lag', [False,1,2,3,4,5,6,7,8,9,10])
            # 避免影响原始数据
            train_df_in_function = self.train_df.copy()
            # 这一段将来应该抽象为函数，服务不同省份的特征需求
            if cube == False:
                #剔除掉所有变量名里包含‘立方’的列
                columns_without_cube = [col for col in train_df_in_function.columns if '立方' not in col]
                train_df_in_function = train_df_in_function[columns_without_cube]
            # 天级别添加滚动统计指标    
            train_df_in_function = tfe.calculate_rolling_statistics(old_df=train_df_in_function, rolling_days=one_rolling_days, method=one_method, cycle=1, dn_num=self.pred_n_end, hour_num=24)
            # 周期为7天的滚动统计指标
            train_df_in_function = tfe.calculate_rolling_statistics(old_df=train_df_in_function, rolling_days=seven_rolling_days, method=seven_method, cycle=7, dn_num=self.pred_n_end, hour_num=24)
            # 周期为28天的滚动统计指标
            train_df_in_function = tfe.calculate_rolling_statistics(old_df=train_df_in_function, rolling_days=twentyeight_rolling_days, method=twentyeight_method, cycle=28, dn_num=self.pred_n_end, hour_num=24)
            # 检测数据集在时间上的连续性，并清理数据集，因为我们之后会用到的时间滞后特征是以数据集的index为轴进行计算的，所以这一步很重要
            #train_df_in_function = verify_data_continuity_and_clean(old_df=train_df_in_function)
            # 以forecast_date，d_n, hour为索引，添加额外的特征
            train_df_in_function = tfe.add_specific_rollingLag_features(df=train_df_in_function, max_hour_lag=max_rollingHour_lag, max_dn_lag=max_rollingDn_lag, max_forecast_day_lag=max_rollingForecastday_lag,day_gap=24*self.pred_n_end)
            train_df_in_function = tfe.add_specific_Lag_features(df=train_df_in_function, max_hour_lag=max_Hour_lag, max_dn_lag=max_Dn_lag, max_forecast_day_lag=max_Forecastday_lag, day_gap=24*self.pred_n_end)
            # 剔除掉train_df里全列都为缺失值的列
            train_df_in_function = tfe.add_lag_power_data(train_df_in_function, mean_lag=power_mean_lag, std_lag=power_std_lag)
            train_df_in_function = train_df_in_function.dropna(axis=1, how='all')
            
            # 训练集选取
            if self.forecast_type == 1:
                train_df_in_function = train_df_in_function.loc[(train_df_in_function['y'] >= 100) & (train_df_in_function['y'] < 100000), :].copy()
            # 光伏剔除0值
            if self.forecast_type == 2:
                train_df_in_function = train_df_in_function.loc[(train_df_in_function['y'] > 0) & (train_df_in_function['y'] < 100000), :].copy()
            # 用于训练的特征名称
            existing_columns = train_df_in_function.columns.tolist()
            # 过滤掉不存在的列
            columns_to_drop = [col for col in self.train_drop_columns if col in existing_columns]
            train_names = list((train_df_in_function.drop(columns=columns_to_drop, errors='ignore')).columns)
            train_df_in_function.to_csv('train_df_in_function.csv', index=False)
            # fit_train仅进行训练，任何对数据集进行处理的操作都不在其函数内进行。
            fit_result = self.fit_train(forecast_type=self.forecast_type,train_df=train_df_in_function,train_start_date=self.train_start_date,model_params=lgb_params,period_length=period_length,train_drop_columns=self.train_drop_columns,train_days=train_days,test_days=self.test_days)
            model_name = f"model_{self.forecast_type}_{self.train_start_date}"
            
            trial.set_user_attr("model", model_name)
            trial.set_user_attr("feature_names", train_names) 
            
            logger.debug(f"we used these features: {train_names}")
            logger.debug(f"we used these params for xgboost: {lgb_params}")
            # 返回用于 Optuna 优化的指标
            return fit_result['mean_mae']
    
    def fit_train(self, forecast_type, train_df, train_start_date, model_params, period_length, train_drop_columns, train_days, test_days):
        """
        """ 
        d_n = self.d_n
        print(f"Now is {datetime.datetime.now()}, we are fitting the model for {self.name}_{train_start_date}")
        train_names = list((train_df.drop(columns=train_drop_columns, errors='ignore')).columns)
        # 特征选择
        logger.debug(f"we will use these features: {train_names} for training")
        train_df_fit = train_df.copy()
        # 转换日期列为 datetime 类型
        train_df_fit['info_date'] = pd.to_datetime(train_df_fit['info_date'])
        # 初始化性能数据列表
        mae_data = []
        model = None  # 初始化model为None
        
        date_range = pd.date_range(start=train_start_date, periods=period_length, freq='-10D')
        
        if train_start_date > date_range.max():
            logger.error(f"data_range {date_range.max()} 超出了 train_start_date {train_start_date}, 会有未来数据泄露风险，请仔细检查")
            raise ValueError(f"data_range {date_range.max()} 超出了 train_start_date {train_start_date}, 会有未来数据泄露风险，请仔细检查")
        
        logger.debug(f"we will use these date range: {date_range} for training")
        # 获取训练和测试日期范围
        for start_date in date_range:
            # 确定训练窗口和测试窗口的结束日期
            train_end_date = start_date - pd.DateOffset(days=train_days - 1)
            test_start_date = start_date + pd.DateOffset(days=test_days)
            test_end_date = start_date + pd.DateOffset(days=1)
            logger.debug(f"we will use train_end_date: {train_end_date}, test_start_date: {test_start_date}, test_end_date: {test_end_date} for training")
            # 确保日期范围在数据集中
            if test_start_date is None or test_start_date > train_df_fit['info_date'].max():
                logger.error(f"Skipping {start_date} - no data for test start date {test_start_date}, our train end info date is {train_df_fit['info_date'].max()}, our train end forecast date is {train_df_fit['forecast_date'].max()}, our train_start_date is {train_start_date}")
                break
            # 根据日期切割训练集,测试集，验证集
            you_can_really_get_data = train_start_date + pd.Timedelta(days=test_days)
            print(f"the size of train_df_fit is {train_df_fit.shape}")
            train_data,train_x,train_y = LongtermXGBDataloader.prepare_data(end_date=train_end_date, start_date=start_date, train_df=train_df_fit, train_drop_columns=train_drop_columns,you_can_really_get_data=you_can_really_get_data)
            test_data,test_x,test_y = LongtermXGBDataloader.prepare_data(end_date=test_end_date, start_date=test_start_date, train_df=train_df_fit, train_drop_columns=train_drop_columns,if_test=True,you_can_really_get_data=you_can_really_get_data)  
            train_feature_names = set(train_data.columns)
            test_feature_names = set(test_data.columns)
            # 查找只在训练集中出现的特征
            only_in_train = train_feature_names - test_feature_names
            # 查找只在测试集中出现的特征
            only_in_test = test_feature_names - train_feature_names
            # 打印结果
            if len(only_in_train) > 0 or len(only_in_test) > 0:
                print("特征只在训练集中出现:", only_in_train)
                print("特征只在测试集中出现:", only_in_test)
            # We will not rely on a single validation set for early stopping during model training anymore. Instead, the validation sets, created at various time points to reflect different historical scenarios, will be utilized to guide Optuna in finding the best hyparameters. The model will be trained comprehensively on the training set, with the aim that hyperparameters ensure effective generalization to the test set. This approach mirrors real-world situations where future data is not available for validation but emphasizes the importance of robust hyperparameter optimization to enhance model performance across different time periods. Good luck.
            #_,valid_x,valid_y = LongtermXGBDataloader.prepare_data(end_date=test_end_date, start_date=test_start_date, #train_df=train_df_fit, train_drop_columns=train_drop_columns)
            print(f"the size of train_x is {train_x.shape}")
            print(f"the size of test_x is {test_x.shape}")
            #print(f"the size of valid_x is {valid_x.shape}")
            # 创建LightGBM的Dataset，注意在这里，我们并没有设置data_seed
            train_data = lgb.Dataset(train_x, label=train_y)
            # 希望模型能够更好的预测远期的数据，因此只使用d_n 10的数据来作为模型停止训练的参考
            #valid_data = lgb.Dataset(valid_x, label=valid_y)  
            # 训练模型
            #model = xgb.XGBRegressor(**xgb_params)
            early_stopping_callback = lgb.early_stopping(
                stopping_rounds=100,
                first_metric_only=False,
                verbose=True,
                min_delta=0.0
            )
            model = lgb.train(model_params,
                              train_set=train_data, 
                              num_boost_round=300)
            # 在测试集上预测
            y_pred = model.predict(test_x, num_iteration=model.best_iteration)
            # 计算性能指标,时间越久权重越大，d_n=1的数据权重为1，d_n=10的数据权重为2，中间区间的数据从1递增到2。以此希望模型能够更好的预测远期的数据
            test_info = test_data[['forecast_date', 'info_date', 'd_n', 'hour']].copy()
            
            weights = np.ones(len(test_info['d_n']))  # 默认权重
            # 在 Python 中，d_n is int 这样的检查实际上是不正确的，因为这会检查 d_n 是否和 int 类型完全相同，而不是 d_n 的值是否为整数类型。如果您想检查一个变量是否为整数类型，应该使用 isinstance(d_n, int)
            max_weight = 2
            unique_dn = test_info['d_n'].unique()
            if isinstance(d_n, int):
                weights = np.where(np.array(test_info['d_n']) == d_n, max_weight, 1)
            elif d_n == 'overlap' or d_n == 'overlap_10':
                d_n_weights = np.linspace(1, max_weight, len(unique_dn))  # 这里的10要改成到底有多少个d_n
                weights = np.array([d_n_weights[int(d_n) - 1] for d_n in test_info['d_n']])  
            elif d_n == 'mean':
                weights = np.ones(len(test_info['d_n']))
            else:
                print("警报！未知的场景设置")
            
            if len(weights) < 1 or len(y_pred) < 1 or len(test_y) < 1:
                print(f"警报！the length of weights is {len(weights)}, the length of y_pred is {len(y_pred)}, the length of test_y is {len(test_y)}")
            weighted_errors = weights * np.abs(test_y - y_pred)  # Compute weighted absolute errors
            weighted_mae = np.sum(weighted_errors) / np.sum(weights)  # Calculate weighted MAE
            # Merge predictions, weights, and related info into one DataFrame
            results = pd.DataFrame({
                'forecast_date': test_info['forecast_date'],
                'info_date': test_info['info_date'],
                'd_n': test_info['d_n'],
                'hour': test_info['hour'],
                'y_pred': y_pred,
                'weights': weights
            })
            mae_data.append(weighted_mae)
            # 添加性能指标到列表
            print("these information will help you to understand the performance of our model")
            print(results)
            print('-----------------------------------------------------')
            
        mean_mae = np.mean(mae_data) 
        #model_name = f"{forecast_type}_{train_start_date}"
        return {'model': model, 'feature_names': train_names, 'mean_mae': mean_mae}

    def predict(self, train_df=None,forecast_date=None,local_path=None,name=None,storage_name=None,train_drop_columns=None,drift_day=None,fix_output=False,save_model=False, load_model=False):
        """
        This function prepares data, loads the best study based on historical data,
        applies feature engineering, and then uses the best model parameters for prediction.

        Parameters:
            train_df (pd.DataFrame, optional): The training dataset. If None, the object's internal dataset is used.
            forecast_date (str or datetime, optional): The starting date for which predictions are to be made.
            local_path (str, optional): Path to save and load files like the study and prediction results. Uses object's path if None.
            name (str, optional): Identifier for the study and output files. Uses object's name if None.
            storage_name (str, optional): Database storage name for Optuna studies. Uses object's storage name if None.
            train_drop_columns (list, optional): List of column names to be excluded from the training data. Uses object's default if None.
        Returns:
            None: This function does not return a value but saves prediction results to CSV files.
        Raises:
            ValueError: If no Optuna study is found after a specified number of attempts.
        Note:
            The function assumes a gap between the forecast_date and the most recent training data 
            (defined by `self.test_days + 2`), to account for the lag in data availability and the time 
            required for parameter tuning.
        """
        d_n = self.d_n
        train_df = self.train_df if train_df is None else train_df
        forecast_date = pd.to_datetime(forecast_date)
        # 这两个变量只是用来告诉你我们预测的是从哪一天到哪一天
        pre_end_date = forecast_date + pd.Timedelta(days=1)
        pre_start_date = forecast_date + pd.Timedelta(days=self.pred_n_end+1)
        # The newest model before forecast day should be (test_days + drift_day) days before forecast day, since our training model need test_days days data to find best params and drift_day days gap in case of no data.
        target_date = pd.to_datetime(forecast_date)
        # train_date helps us to find the best model params before forecast day
        # however, we can use the newest data before forecast day to train our model for prediction
        # therefore, you should pay attention in prepare function to make sure the date is meet your expectation
        # 假如forecast_date=0101，test_day=10，drift_day=1，那么train_date=1221
        train_date = target_date - pd.Timedelta(days=(self.test_days + self.drift_day))
        
        local_path = self.local_path if local_path is None else local_path
        local_path = os.path.join(local_path, f"d_n_{d_n}")
        if not os.path.exists(local_path):
            os.makedirs(local_path)
            
        name = self.name if name is None else name
        if storage_name is None:
            print(f"No storage name is given, we will use {self.storage_name}")
            storage_name = self.storage_name
        train_drop_columns = self.train_drop_columns if train_drop_columns is None else train_drop_columns
        
        try:
            # Create a connection to the storage
            storage = optuna.storages.RDBStorage(storage_name)
            # Get all study summaries
            all_study_summaries = optuna.study.get_all_study_summaries(storage=storage)
            print("Available studies in the storage:")
            for study_summary in all_study_summaries:
                print(study_summary.study_name)
        except Exception as e:
            logger.error(f"Error accessing storage: {e}")
            raise
        
        study_name = f"{name}_{train_date}"
        # 尝试加载study，如果未找到则减去一天
        study_name = foa.find_correct_study_name(end_date=train_date, storage=storage, study_name=study_name)
        study = optuna.load_study(study_name=study_name, storage=storage)

        best_params = study.best_params
        # model_params是喂给lightGBM模型的参数
        model_params = generate_model_params_from_best(best_params)
        model_params['num_iterations'] = 800
        if fix_output is True:
            model_params['deterministic'] = True
            model_params['seed'] = 311
            model_params['data_random_seed'] = 311
            model_params['num_threads'] = 1
            print(f"Detected fix_output is True, we will fix the output, by setting the seed as {model_params['seed']} and deterministic as {model_params['deterministic']} and data_random_seed as {model_params['data_random_seed']}") 
        print(f"now we will use these params for model training: {model_params}")
        
        valid_model_params = model_params.copy()
        # 训练阶段，无验证集的模型的训练最大轮次将使用超参数，有验证集的模型的训练最大轮次设置为1000。
        valid_model_params['num_iterations'] = 1600
        
        # 准备noseed的模型参数集，free固定性
        noseed_model_params = model_params.copy()
        noseed_model_params['deterministic'] = False
        noseed_model_params['seed'] = None
        noseed_model_params['data_random_seed'] = None
        
        noseed_valid_model_params = noseed_model_params.copy()
        # 训练阶段，无验证集的模型的训练最大轮次将使用超参数，有验证集的模型的训练最大轮次设置为1000。
        noseed_valid_model_params['num_iterations'] = 1600
        # 预测forecast_date为基准未来d_n1-10天的数据,例如今天0101，那么获取0102-0111的info_date的天气数据
        # predict_date包含了过去40天以及未来10天的天气数据
        predict_data, _ = LongtermXGBDataloader.prepare_predict_data(forecast_date=forecast_date,forecast_type=self.forecast_type,weather_file=self.weather_file,region=self.region,train_drop_columns=train_drop_columns,forecast_target=self.forecast_target,local_path=local_path,pred_n_end=self.pred_n_end)
        
        forecast_date_str = forecast_date.strftime('%Y-%m-%d')
        pre_end_date_str = pre_end_date.strftime('%Y-%m-%d')
        # 使用格式化的字符串构建文件路径
        predict_data_filename = f"{forecast_date_str}_{pre_end_date_str}_predict_data.csv"
        predict_data_file_path = os.path.join(local_path, predict_data_filename )        
        #predict_data.to_csv(os.path.join(local_path, predict_data_file_path), index=False)
        # 从最佳参数中添加特征        
        train_df = add_features_from_bestParams(df=train_df,best_params=best_params,pred_n_end=self.pred_n_end)
        predict_data = add_features_from_bestParams(df=predict_data,best_params=best_params,pred_n_end=self.pred_n_end)
        #pridcit_data_check = f"{forecast_date_str}_{pre_end_date_str}_check_data.csv"
        #ensure_directory_exists(local_path)
        #predict_data.to_csv(os.path.join(local_path, pridcit_data_check), index=False)
        # 在这里取forecast_date当天和前一天的数据，因为在对d_n=9和10的预测数据进行调整时，需要用到这两天d_n=1的数据
        pre_forecast_date = forecast_date - pd.Timedelta(days=1)
        #predict_data = predict_data.loc[predict_data['forecast_date'] == forecast_date].copy()
        print("预测数据的forecast_date信息")
        print(predict_data['forecast_date'].tail(5))
        print("forecast_date的值和类型:")
        print(forecast_date, type(forecast_date))
        print("pre_forecast_date的值和类型:")
        print(pre_forecast_date, type(pre_forecast_date))
        # 打印 predict_data['forecast_date'] 列的类型
        print("predict_data['forecast_date'] 列的类型:")
        print(predict_data['forecast_date'].dtype)
        predict_data = predict_data.loc[(predict_data['forecast_date'] == forecast_date) | (predict_data['forecast_date'] == pre_forecast_date)].copy()
        print("(predict_data['forecast_date'] == forecast_date) | (predict_data['forecast_date'] == pre_forecast_date)操作后的DataFrame信息:")
        print(predict_data['forecast_date'].tail(5))
        predict_data_file_path = os.path.join(local_path, predict_data_file_path)
        ensure_directory_exists(predict_data_file_path)
        predict_data.to_csv(predict_data_file_path, index=False)
        # 如果save_model==True，创建当期文件夹
        model_path = os.path.join(local_path, f"{name}_{forecast_date_str}_{pre_end_date_str}")
        if save_model == True and not os.path.exists(model_path):
            os.makedirs(model_path)
        
        train_size = best_params['train_days']
        train_df_1_end_date = train_date - pd.Timedelta(days=train_size)
        # 注意这里的train_df_1是包含train_start_date的,目的是完美复刻训练集的数据
        # 假设forecast_date=0101，你可以用1231及之前的数据来进行训练
        you_can_really_get_data = forecast_date - pd.Timedelta(days=-1)
        train_df_1,train_df_1_x,train_df_1_y = LongtermXGBDataloader.prepare_data(end_date=train_df_1_end_date, start_date=train_date, train_df=train_df, train_drop_columns=train_drop_columns,you_can_really_get_data=you_can_really_get_data)
        
        train_data_for_predicions1 = f"{name}_{forecast_date.strftime('%Y-%m-%d')}_trainstart{train_date.strftime('%Y-%m-%d')}_end{train_df_1_end_date.strftime('%Y-%m-%d')}for_predicions1.csv"
        #train_df_1.to_csv(os.path.join(local_path, train_data_for_predicions1), index=False)
        
        # 超参数搜索的时候会对不同d_n的数据给与不同的权重，但在训练预测阶段却没有这种权重的不同。
        # 可能的解决办法：A，在训练预测阶段设定验证集，内容为训练周期内对应的d_n权重最大的d_n数据。B，在训练预测阶段构建的训练集，只选用d_n权重最大的d_n数据。
        # d_n=False: 超参数搜索阶段，验证集不设置权重。训练阶段不设置验证集和早停机制。
        # d_n='overlap': 超参数搜索阶段，验证集为d_n=1为权重1，然后依次递增，直到d_n=10为权重2。训练阶段不设置验证集和早停机制。
        # d_n=[1,10]: 超参数搜索阶段设定d_n=N的权重为2，其余d_n为1的验证集。训练阶段设置训练集里d_n=N的子集为验证集，以此设定早停机制。
        # d_n='overlap_10': 超参数搜索阶段，验证集为d_n=1为权重1，然后依次递增，直到d_n=10为权重2。训练阶段设置训练集里d_n=10的子集为验证集，以此设定早停机制。
        if d_n != 'mean' and d_n != 'overlap':
            if isinstance(d_n, int):
                vali_df_1_dn,vali_df_1_dn_x,vali_df_1_dn_y = LongtermXGBDataloader.prepare_data(end_date=train_df_1_end_date, start_date=train_date, train_df=train_df, train_drop_columns=train_drop_columns,you_can_really_get_data=you_can_really_get_data,d_n=d_n)
            if d_n == 'overlap_10':
                vali_df_1_dn,vali_df_1_dn_x,vali_df_1_dn_y = LongtermXGBDataloader.prepare_data(end_date=train_df_1_end_date, start_date=train_date, train_df=train_df, train_drop_columns=train_drop_columns,you_can_really_get_data=you_can_really_get_data,d_n=10)       
        # 找出存在于best_feature_names中但不在train_df_1列中的列名
        #missing_columns = best_feature_names_set - train_df_1_columns_set
        #logger.debug("列名在best_feature_names中但不在train_df_1中的列名: %s", missing_columns)
        existing_columns = train_df_1.columns.tolist()
        # 过滤掉不存在的列
        columns_to_drop = [col for col in train_drop_columns if col in existing_columns]
        train_df_1_x = np.array(train_df_1.drop(columns=columns_to_drop, errors='ignore'))
        existing_columns = predict_data.columns.tolist()
        # 过滤掉不存在的列
        columns_to_drop = [col for col in train_drop_columns if col in existing_columns]
        predict_x = np.array(predict_data.drop(columns=columns_to_drop, errors='ignore'))
        
        dataset_params = {}
        if fix_output is True:
            dataset_params = {"data_random_seed": 311}
            print(f"Detected fix_output is True, we will fix the dataset output, by setting the data_random_seed as {dataset_params['data_random_seed']}") 
        # 创建LightGBM的Dataset
        train_data_1 = lgb.Dataset(train_df_1_x, label=train_df_1_y, params=dataset_params)
        if d_n != 'mean' and d_n != 'overlap':
            valid_df_1 = lgb.Dataset(vali_df_1_dn_x, label=vali_df_1_dn_y, params=dataset_params)
        # 训练模型
        early_stopping_callback = lgb.early_stopping(
            stopping_rounds=100,
            first_metric_only=False,
            verbose=True,
            min_delta=0.0
        )
        if load_model and os.path.exists(model_path):    
            model_1_path = os.path.join(model_path, f"{name}_{forecast_date_str}_{pre_end_date_str}_model_1.bin")
            print(f"Loading model_1 from {model_1_path}")
            # 如果指定了加载模型，且文件存在，则加载模型
            model_1 = lgb.Booster(model_file=model_1_path)
        else:
            model_1 = lgb.train(model_params,
                                train_set=train_data_1)
        
        print(f"The params are for model_1: {model_1.params}")
        
        model_1_noseed = lgb.train(noseed_model_params,
                            train_set=train_data_1)   
        print(f"The params are for model_1_noseed: {model_1_noseed.params}")
        
        if save_model == True:
            model_1_filename = f"{name}_{forecast_date_str}_{pre_end_date_str}_model_1.bin"
            model_1_filepath = os.path.join(model_path, model_1_filename)
            model_1.save_model(model_1_filepath, num_iteration=model_1.best_iteration)
            model_1_noseed_filename = f"{name}_{forecast_date_str}_{pre_end_date_str}_model_1_noseed.bin"
            model_1_noseed_filepath = os.path.join(model_path, model_1_noseed_filename)
            model_1_noseed.save_model(model_1_noseed_filepath, num_iteration=model_1_noseed.best_iteration)
                    
        if d_n != 'mean' and d_n != 'overlap':
            model_1_valid = lgb.train(params=valid_model_params,
                            train_set=train_data_1, 
                            valid_sets=[valid_df_1],
                            callbacks=[early_stopping_callback]
                            )
            print(f"The params are for model_1_valid: {model_1_valid.params}")
            model_1_valid_noseed = lgb.train(params=noseed_valid_model_params,
                            train_set=train_data_1,
                            valid_sets=[valid_df_1],
                            callbacks=[early_stopping_callback]
                            )
            print(f"The params are for model_1_valid_noseed: {model_1_valid_noseed.params}")
        # 测试的初始日期
        y_pre_test_1 = model_1.predict(predict_x, num_iteration=model_1.best_iteration)
        y_pre_test_1_noseed = model_1_noseed.predict(predict_x, num_iteration=model_1_noseed.best_iteration)
        if d_n != 'mean' and d_n != 'overlap':
            y_pre_test_1_valid = model_1_valid.predict(predict_x, num_iteration=model_1_valid.best_iteration)
            y_pre_test_1_valid_noseed = model_1_valid_noseed.predict(predict_x, num_iteration=model_1_valid_noseed.best_iteration)  
                   
        # y_pre_test_3的模型是从forecast_date前一天开始训练的    
        daily_train_end_date, daily_train_start_date = None, None
        daily_train_end_date = forecast_date - pd.Timedelta(days=train_size) 
        daily_train_start_date = forecast_date - pd.Timedelta(days=1) #-1可能有缺失值，需检查。  
        train_daily,train_daily_x,train_daily_y = LongtermXGBDataloader.prepare_data(end_date=daily_train_end_date, start_date=daily_train_start_date, train_df=train_df, train_drop_columns=train_drop_columns,you_can_really_get_data=you_can_really_get_data)
        if d_n != 'mean' and d_n != 'overlap':
            print(f"we will use d_n={d_n} to validate our model")
            vali_df_3_dn,vali_df_3_dn_x,vali_df_3_dn_y = LongtermXGBDataloader.prepare_data(end_date=daily_train_end_date, start_date=daily_train_start_date, train_df=train_df, train_drop_columns=train_drop_columns,you_can_really_get_data=you_can_really_get_data,d_n=d_n)
            
        logger.info(f"now our train data index is from {train_daily['info_date'].min()} to {train_daily['info_date'].max()}")
        
        train_data_for_predicions3 = f"{name}_{forecast_date.strftime('%Y-%m-%d')}_trainstart{daily_train_start_date.strftime('%Y-%m-%d')}_end{daily_train_end_date.strftime('%Y-%m-%d')}for_predicions3.csv"
        #train_daily.to_csv(os.path.join(local_path, train_data_for_predicions3), index=False)
         
        train_data_3 = lgb.Dataset(train_daily_x, label=train_daily_y, params=dataset_params)
        if d_n != 'mean' and d_n != 'overlap':
            valid_df_3 = lgb.Dataset(vali_df_3_dn_x, label=vali_df_3_dn_y, params=dataset_params)
            
        if load_model and os.path.exists(model_path):
            model_3_path = os.path.join(model_path, f"{name}_{forecast_date_str}_{pre_end_date_str}_model_3.bin")
            print(f"Loading model_3 from {model_3_path}")
            model_3 = lgb.Booster(model_file=model_3_path)
        else:    
            model_3 = lgb.train(model_params,
                                train_set=train_data_3)
        print(f"The params are for model_3: {model_3.params}")
        if load_model and os.path.exists(model_path):
            model_3_noseed_path = os.path.join(model_path, f"{name}_{forecast_date_str}_{pre_end_date_str}_model_3_noseed.bin")
            print(f"Loading model_3 from {model_3_noseed_path}")
            model_3_noseed = lgb.Booster(model_file=model_3_noseed_path)
        else:
            model_3_noseed = lgb.train(noseed_model_params,
                                train_set=train_data_3)
        print(f"The params are for model_3_noseed: {model_3_noseed.params}")
        
        if save_model == True:
            model_3_filename = f"{name}_{forecast_date_str}_{pre_end_date_str}_model_3.bin"
            model_3_filepath = os.path.join(model_path, model_3_filename)
            model_3.save_model(model_3_filepath, num_iteration=model_3.best_iteration)
            model_3_noseed_filename = f"{name}_{forecast_date_str}_{pre_end_date_str}_model_3_noseed.bin"
            model_3_noseed_filepath = os.path.join(model_path, model_3_noseed_filename)
            model_3_noseed.save_model(model_3_noseed_filepath, num_iteration=model_3_noseed.best_iteration)
        
        if d_n != 'mean' and d_n != 'overlap':
            model_3_valid = lgb.train(params=valid_model_params,
                            train_set=train_data_3,
                            valid_sets=[valid_df_3],
                            callbacks=[early_stopping_callback]
                            )
            print(f"The params are for model_3_valid: {model_3_valid.params}")
            model_3_valid_noseed = lgb.train(params=noseed_valid_model_params,
                            train_set=train_data_3,
                            valid_sets=[valid_df_3],
                            callbacks=[early_stopping_callback]
                            )
            print(f"The params are for model_3_valid_noseed: {model_3_valid_noseed.params}")
        # 预测未来10天的数据
        y_pre_test_3 = []
        y_pre_test_3_noseed = []
        
        y_pre_test_3 = model_3.predict(predict_x, num_iteration=model_3.best_iteration)
        y_pre_test_3_noseed = model_3_noseed.predict(predict_x, num_iteration=model_3_noseed.best_iteration)
        if d_n != 'mean' and d_n != 'overlap':
            y_pre_test_3_valid = model_3_valid.predict(predict_x, num_iteration=model_3_valid.best_iteration)
            y_pre_test_3_valid_noseed = model_3_valid_noseed.predict(predict_x, num_iteration=model_3_valid_noseed.best_iteration)
        
        # 从 predict_data 中提取 'forecast_date', 'info_date', 'd_n'，'hour' 方便和预测结果合并
        date_info = predict_data[['forecast_date', 'info_date', 'd_n', 'hour']]
        date_info = date_info.reset_index(drop=True)
        # 将预测结果转换为 DataFrame
        predictions_1 = pd.DataFrame(y_pre_test_1, columns=['predictions_1'])
        predictions_1_noseed = pd.DataFrame(y_pre_test_1_noseed, columns=['predictions_1_noseed'])
        predictions_3 = pd.DataFrame(y_pre_test_3, columns=['predictions_3'])
        predictions_3_noseed = pd.DataFrame(y_pre_test_3_noseed, columns=['predictions_3_noseed'])
        if d_n != 'mean' and d_n != 'overlap':
            predictions_1_valid = pd.DataFrame(y_pre_test_1_valid, columns=['predictions_1_valid'])
            predictions_1_valid_noseed = pd.DataFrame(y_pre_test_1_valid_noseed, columns=['predictions_1_valid_noseed'])
            predictions_3_valid = pd.DataFrame(y_pre_test_3_valid, columns=['predictions_3_valid'])
            prediction_3_valid_noseed = pd.DataFrame(y_pre_test_3_valid_noseed, columns=['predictions_3_valid_noseed'])

        # 将预测结果合并到 date_info DataFrame
        result_df = pd.concat([date_info, predictions_1], axis=1)
        if d_n != 'mean' and d_n != 'overlap':
            df_predictions = pd.concat([result_df, predictions_3, predictions_1_noseed, predictions_3_noseed,predictions_1_valid,predictions_3_valid,predictions_1_valid_noseed,prediction_3_valid_noseed], axis=1)
        else:
            df_predictions = pd.concat([result_df, predictions_3, predictions_1_noseed, predictions_3_noseed], axis=1)
        # 对预测结果进行调整，如果不需要调整，直接屏蔽这一行即可
        adjust_predictions = adjust_predicition(forecast_date=forecast_date,df=df_predictions,lower_pct = 0.01,upper_pct = 0.9,bday_offset = 5,forecast_type = self.forecast_type,forecast_target = self.forecast_target,region = self.region)
        
        adjust_prediction_path = os.path.join(local_path, f"{name}_{forecast_date.strftime('%Y-%m-%d')}_adjust_predictions.csv")
        # 只需forecast_date当天的数据
        adjust_predictions = adjust_predictions.loc[adjust_predictions['forecast_date'] == forecast_date].copy()
        adjust_predictions = adjust_predictions.reset_index(drop=True)
        adjust_predictions.to_csv(adjust_prediction_path, index=False)
        
        df_predictions = df_predictions.loc[df_predictions['forecast_date'] == forecast_date].copy()
        df_predictions = df_predictions.reset_index(drop=True)
        # 创建一个包含预测值的数据框

        df_params = pd.DataFrame([study.best_params])

        train_date = train_date.strftime('%Y-%m-%d %H:%M:%S')
        train_date = train_date.replace(':', '_').replace(' ', '_')        
        forecast_date = forecast_date.strftime('%Y-%m-%d %H:%M:%S')
        forecast_date = forecast_date.replace(':', '_').replace(' ', '_')
        pre_start_date = pre_start_date.strftime('%Y-%m-%d %H:%M:%S')
        pre_start_date = pre_start_date.replace(':', '_').replace(' ', '_')
        
        df_predictions_path = os.path.join(local_path, f"{name}_{train_date}_predictions_{forecast_date}_{pre_start_date}.csv")
        df_params_path = os.path.join(local_path, f"{name}_{train_date}_params_{forecast_date}_{pre_start_date}.csv")
        
        df_predictions.to_csv(df_predictions_path, index=False)
        df_params.to_csv(df_params_path, index=False)  
        #res = self.to_mysql(y_pre_test_3_valid,df_params) 
        #return res
    
    def to_mysql(self,pre_numpy,date_info):
        if isinstance(pre_numpy, np.ndarray):
            pre_data = pre_numpy.flatten()
        else:
            pre_data = np.array(pre_numpy).flatten()
        processed_data = DataHelper.f24t96(pre_data, "skip-linear-interpolate")
        # 将处理后的数据转换为 DataFrame
        processed_data_df = pd.DataFrame(processed_data, columns=['y_pre'])
        # 重复 date_info 中的每一行，以适应 96 点的预测结果
        date_info_96 = pd.DataFrame(np.repeat(date_info.values, 4, axis=0), columns=date_info.columns)
        date_info_96['time_96'] = np.tile(np.arange(1, 97), len(date_info) // 24)
        date_info_96 = date_info_96.reset_index(drop=True)
        # 将处理后的数据与 date_info_96 合并
        result_df = pd.concat([date_info_96, processed_data_df], axis=1)
        result_df['forecast_target'] = self.forecast_target
        result_df['forecast_type'] = self.forecast_type
        result_df['region'] = self.region
        result_df['query_date'] = result_df['forecast_date'].str[:10] # 取date_info_96['query_datetime']每一个数值的前10个字符串[:10]
        result_df['name'] = self.alg_name
        
        db_cfg = "mysql_research_test"
        # 先用"mysql_research_test"测试几天，没有问题了就换成"mysql_research_rw"
        res = PowerHelper.to_mysql(db_cfg, result_df)
        return res


def adjust_predicition(forecast_date=None,df=None,lower_pct = 0.01,upper_pct = 0.9,bday_offset = 3,forecast_type = None,forecast_target = None,region = None):
    """
    Adjusts prediction data for a specified forecast date by applying clipping and smoothing operations based on historical power data.

    Notes:
        # forecast_date减去1天后称之为Aday，forecast_date减去3天后称之为Bday，
        # 取info_date=Aday到Bday的y，称之为real_data
        # 取forecast_date当天和第二天的基于d_n=1的风速信息预测得到的功率数据，称之为predict_data，
        # 将real_data和predict_data两者合并后取lower_pct = 0.01，upper_pct = 0.9，
        # 预测值不得超过upper_pct，不得低于lower_pct。

    Examples:
        >>> adjusted_predictions = adjust_prediction(
                forecast_date=pd.Timestamp('2022-01-01'),
                df=predictions_df,
                lower_pct=0.05,
                upper_pct=0.95,
                bday_offset=5,
                forecast_type=1,
                forecast_target=1,
                region='山东'
            )
    """
    new_pred = df.copy()
    power_df = LongtermXGBDataloader.process_allcondition_power_data(query_datetime=str(forecast_date),
                                                       forecast_type=forecast_type, forecast_target=forecast_target,
                                                       region=region, n_day=bday_offset+1)
    Bday = forecast_date - pd.Timedelta(days=bday_offset)
    Aday = forecast_date - pd.Timedelta(days=1)
    power_df['info_date'] = pd.to_datetime(power_df['info_date'])
    power_window_data = power_df[(power_df['info_date'] >= Bday) & (power_df['info_date'] <= Aday)].copy()
    #取forecast_date当天和第二天的基于d_n=1的风速信息预测得到的功率数据
    predict_Aday = forecast_date + pd.Timedelta(days=1)
    predict_Bday = forecast_date 
    # print出predict_data的info_date信息和d_n的信息
    print(f"our predict data info_dates are {df['info_date'].unique()}, and d_n are {df['d_n'].unique()}")
    print(f"now we are going to cut the predict_data from {predict_Bday} to {predict_Aday}")
    predict_data = df[(df['info_date'] >= predict_Bday) & (df['info_date'] <= predict_Aday)].copy()
    
    predict_data = predict_data[(predict_data['d_n'] < 2)]
    predict_data['y'] = predict_data['predictions_1']
    # 筛选对应时间窗口的数据
    window_data = pd.concat([power_window_data, predict_data], ignore_index=True)
    # 只计算大于0的功率值
    window_data = window_data[window_data['y'] > 0].copy()

    min_y = window_data['y'].min()
    max_y = window_data['y'].max()
    #unique_data = window_data['y'].drop_duplicates()
    #percentile_95 = unique_data.quantile(upper_pct)
    #percentile_5 = unique_data.quantile(lower_pct)
    percentile_95 = window_data['y'].quantile(upper_pct)
    percentile_5 = window_data['y'].quantile(lower_pct)
    # 为包含"predictions"的每个列应用处理逻辑
    prediction_cols = [col for col in new_pred.columns if 'predictions' in col]
    for col in prediction_cols:
        new_pred[f'limited_min_max_{col}'] = new_pred[col].clip(lower=min_y, upper=max_y)
        new_pred[f'limited_percentile_{col}'] = new_pred[col].clip(lower=percentile_5, upper=percentile_95)
        new_pred[f'smoothed_min_max_{col}'] = new_pred[col].ewm(alpha=0.1).mean().clip(lower=min_y, upper=max_y)
        new_pred[f'smoothed_percentile_{col}'] = new_pred[col].ewm(alpha=0.1).mean().clip(lower=percentile_5, upper=percentile_95)
    #dn_10_data.to_csv(r'C:/Users/12432/Documents/Lyuhong_dn10_prediction.csv',index=False)
    return new_pred.reset_index(drop=True)

def performance_check(df):
    new_df = df.copy()
    # 重新计算每个forecast_date下的准确率，使用不同的限制和平滑后的预测值
    # 定义预测值列名
    pred_columns = [col for col in new_df.columns if 'predictions' in col]
    # 计算每天每种预测的MAE
    mae_daily_all_preds = {
        col: new_df.groupby('info_date').apply(lambda df: np.mean(np.abs(df[col] - df['y'])))
        for col in pred_columns
    }
    # 计算每小时每种预测的MAE
    mae_hourly_all_preds = {
        col: new_df.groupby(['info_date', 'time_24']).apply(lambda df: np.abs(df[col] - df['y']))
        for col in pred_columns
    }
    # 在现有函数中整合MAE计算
    performance_by_forecast_date_modified = new_df.groupby('forecast_date').apply(lambda df: {
        **{
            f'accuracy_{col}': 1 - abs(np.mean(df[col]) - np.mean(df['y'])) / np.mean(df['y']) if np.mean(df['y']) != 0 else float('nan')
            for col in pred_columns
        },
        **{
            f'day_level_mae_{col}': mae_daily_all_preds[col].loc[df['info_date'].iloc[0]] if df['info_date'].iloc[0] in mae_daily_all_preds[col].index else float('nan')
            for col in pred_columns
        },
        **{
            f'hour_level_mae_{col}_mean': np.mean([
                mae_hourly_all_preds[col].loc[(date, hour)]
                for date in df['info_date'].unique() 
                for hour in df['time_24'].unique()
                if (date, hour) in mae_hourly_all_preds[col].index
            ])
            for col in pred_columns
        }
    }).apply(pd.Series)
    return performance_by_forecast_date_modified


# 以下是一些辅助函数，用于处理数据和特征工程
def filter_lag_columns(df:pd.DataFrame, lag_step: Union[bool, int]):
    """
    根据给定的lag步长从DataFrame中过滤列。

    该函数根据lag_step的值对DataFrame的列进行筛选：
    - 如果lag_step为False，剔除所有包含'lag'的列。
    - 如果lag_step为1，保留所有列。
    - 如果lag_step为其他正整数，仅保留以'lag_'开头且符合步长规则的列，以及不包含'lag'的列。

    参数:
    df (pd.DataFrame): 需要筛选列的DataFrame。
    lag_step (bool or int): 用于筛选列的lag步长。
                            如果为False，则剔除所有包含'lag'的列；
                            如果为1，则保留所有列；
                            如果为其他正整数，则根据步长规则筛选列。

    返回:
    pd.DataFrame: 筛选后的DataFrame。
    """
    if lag_step == False:
        # 剔除所有包含 'lag' 的列
        filtered_columns = [col for col in df.columns if 'lag' not in col]
    elif lag_step == 1:
        # 保留所有列
        filtered_columns = df.columns
    else:
        # 保留步长为 lag_step 的 lag_{i} 列，以及不包含 'lag' 的列
        lag_cols = [f'lag_{i}_' for i in range(1, 26, lag_step)]
        filtered_columns = [col for col in df.columns if 'lag' not in col or col in lag_cols]

    return df[filtered_columns]

def add_lag_data(train_df, step):
    """
    添加滞后数据到DataFrame中。该函数目前针对风速数据进行滞后处理，但未来可扩展至光伏、温度、湿度等其他类型的数据。滞后数据的添加有助于时间序列分析，尤其是在进行天气预测或其他基于时间序列的预测模型中。

    参数:
        train_df (pd.DataFrame): 需要添加滞后特征的训练数据集，应包含需要进行滞后处理的时间序列列。
        step (int or False): 滞后的时间步长，指定数据应滞后的具体时间长度。例如，step=1 表示数据集中的每个值将被其前一个时间点的值替换。如果为False，则不执行添加滞后数据的操作，直接返回原始DataFrame。

    返回值:
        pd.DataFrame: 经过处理后添加了滞后数据的DataFrame。如果step为False，则返回未修改的原始DataFrame。

    注意:
        - 此函数在添加滞后特征时会丢弃包含任何滞后特征缺失值的行，这可能会导致返回的DataFrame与输入的DataFrame在行数上有所不同。
        - 函数当前只支持对风速数据进行滞后处理，但设计上允许未来扩展以支持更多类型的数据。
        - 确保传入的DataFrame已按照'forecast_date', 'info_date', 'd_n'等列适当排序，以确保滞后数据的正确性。
    
    Returns:
        pd.DataFrame: 添加了滞后数据的DataFrame。
    """
    # 首先，根据'forecast_date'，'info_date'，'d_n'列排序
    df_sorted = train_df.sort_values(by=['forecast_date', 'info_date', 'd_n'])
    # 重置索引，丢弃旧的索引
    df_sorted.reset_index(drop=True, inplace=True)
    
    if step == False:
        logger.debug("we will not add lag data")
        return df_sorted
    # 动态识别需要添加滞后特征的列
    lag_columns = []  # 存储所有滞后特征列名的列表
    target_columns = [col for col in df_sorted.columns if '风速_平均_100米_城市加权' in col or '风速_平均_100米_省内' in col]

    # 现在，我们可以安全地应用shift操作来创建滞后特征
    # 例如，为'forecast_date'创建一个滞后1的特征
    for col in target_columns:
        for i in range(1, 26, step):  # 假设我们对过去1到25个时间步的数据感兴趣
            lag_col_name = f"{col}_lag_{i}"  # 构造滞后特征的列名
            df_sorted[lag_col_name] = df_sorted[col].shift(i)  # 创建滞后特征
            lag_columns.append(lag_col_name)
    # 移除包含新增滞后特征缺失值的行
    df_sorted = df_sorted.dropna(subset=lag_columns)
    return df_sorted

def shanxi_power_limitation(power_df, power_start_date, power_end_date, forecast_type, forecast_target, region):
    # 山西省限电逻辑
    if (region in '山西') & (forecast_target == 2):
        sql = """
        select id as province_id 
        from province 
        where province like 'province_value%'
        """
        sql = sql.replace('province_value', region)
        province_df = pd.DataFrame(select_sql("mysql_research_rw", sql))
        province_id = np.max(province_df['province_id'])
        sql = """
        select
        info_date,
        CONCAT_WS(':',if(time_n<10,concat('0',time_n),time_n),'00','00') as time_24,
        'yes' as is_limit 
        from
        (
        select
        info_date,
        ceil(((cast(substr(time_96,1,2) as signed)*60+cast(substr(time_96,4,5) as signed))/15)/4)-1 as time_n
        from power_limit_quarterly
        where info_date between 'power_start_date' and 'power_end_date'
        and area='全省'
        and province_id=province_id_value
        and forecast_type=forecast_type_value
        group by 
        info_date,
        ceil(((cast(substr(time_96,1,2) as signed)*60+cast(substr(time_96,4,5) as signed))/15)/4)-1
        )t
        """
        sql = sql.replace('power_start_date', power_start_date)
        sql = sql.replace('power_end_date', power_end_date)
        sql = sql.replace('province_id_value', str(province_id))
        sql = sql.replace('forecast_type_value', str(forecast_type))
        limit_df = pd.DataFrame(select_sql("mysql_research_backup", sql))
        if len(limit_df) > 0:
            limit_df['info_date'] = limit_df['info_date'].astype(str)
            temp_df = pd.merge(power_df, limit_df, how='left', on=['info_date', 'time_24'])
            power_df = temp_df.loc[temp_df['is_limit'] != 'yes', ['y', 'info_date', 'time_24']].copy()
            print(f'限电时段剔除完成')
    else:
        print(f'非山西省或非实际功率预测，不进行限电时段剔除')
        raise ValueError('forecast_target or region参数错误')
    return power_df

def process_single_task(train_df=None, forecast_type=None, name=None, train_start_date=None, local_path=None):
    train_start_date = pd.to_datetime(train_start_date)
    if test_end_date is None:
        test_end_date = train_start_date + pd.Timedelta(days=1)
    if test_start_date is None:
        test_start_date = train_start_date + pd.Timedelta(days=10)
    if pre_end_date is None:
        pre_end_date = test_start_date + pd.Timedelta(days=1)
    if pre_start_date is None:
        pre_start_date = test_start_date + pd.Timedelta(days=10)
    # copy操作会在optuna每一个trial进行，因为trial会对数据集进行特征工程，所以这里不需要copy
    tuning_daily = LongtermXGBDataloader(train_df=train_df, forecast_type=forecast_type, name=name, train_start_date=train_start_date, local_path = local_path)
    tuning_result = tuning_daily.tuning_xgb()
    #tuning_result = tuning_xgb(train_df=train_df,forecast_type=forecast_type,train_start_date=train_start_date,name=name)
    logger.info(f"tuning_xgb for {name}_{train_start_date} has completed.")
    # 确保 test_start_date 在数据范围内
    last_info_date = pd.to_datetime(train_df['info_date']).iloc[-1]
    # 检查 test_start_date 是否超出范围
    if test_start_date > last_info_date:
        logger.warning(f"test_start_date {test_start_date} is beyond the last info_date {last_info_date}, using the last info_date instead.")
        test_start_date = last_info_date
    # 然后执行 predict_test
    logger.info(f"now we will use {test_start_date} to predict_test for {name}")
    #在这里进行数据copy，因为new_predict会对数据集进行特征工程
    train_df_predict = train_df.copy()
    #new_predict(train_df=train_df_predict,name=name,train_start_date=train_start_date,pre_start_date=pre_start_date,test_end_date=test_end_date,pre_end_date=pre_end_date,local_path=local_path)
    tuning_daily.new_predict()
    return tuning_result

def process_dates_and_execute_tasks(train_df, forecast_type, name, local_path):
    # 确保日期字段是 datetime 类型
    train_df['info_date'] = pd.to_datetime(train_df['info_date'])
    # 获取所有唯一日期，并剔除缺失数据
    unique_dates = train_df['info_date'].dropna().unique()
    unique_dates.sort() 
    logger.info(f"unique_dates is from {unique_dates[0]} to {unique_dates[-1]}")
    
    len_date = len(unique_dates)
    # 计算可以选择的最大日期数
    max_dates = min((len_date - 21) // 30, 12)
    if len_date < 21 + 30 * max_dates:
        logger.warning(f"unique_dates {len_date} is less than 381 days, so we will use all dates")
    # 生成日期列表
    #-21是因为需要10天测试集和10天验证集，再加上1天的滞后
    dates = [unique_dates[-21 - 30 * i] for i in range(max_dates)]
    dates = dates[::-1]  # 确保日期是升序排列
    logger.info(f"{name}'s training will based on these dates: {dates}")
    last_tuning_result = None
    # 并行执行每一对任务
    with concurrent.futures.ProcessPoolExecutor(max_workers=15) as executor:
        futures = [executor.submit(process_single_task, train_df=train_df, forecast_type=forecast_type, name=name, train_start_date=date,local_path=local_path) for date in dates]
        
        # 等待所有任务完成
        for future in concurrent.futures.as_completed(futures):
            last_tuning_result = future.result()

    return last_tuning_result

def calculate_rolling_statistics(old_df, rolling_days, method, cycle):
    """
    计算并添加滚动统计数据至DataFrame中。此函数可应用于时间序列数据，如风速，以计算滚动平均值和标准差。
    
    参数:
        old_df (pd.DataFrame): 包含原始时间序列数据的DataFrame。应该包括'forecast_date'，'d_n'，'hour'，以及至少一个数据列。
        rolling_days (list): 滚动统计的天数，以列表形式给出，例如[3, 7, 14]代表计算3天、7天和14天的滚动统计数据。
        method (dict): 一个字典，指定哪些统计方法应用于哪些滚动周期。例如，{'mean': [True, False, True], 'std': [True, True, False]}代表对第一个和第三个滚动周期计算平均值，对第一个和第二个滚动周期计算标准差。
        cycle (int): 表示时间周期的整数，常见的值包括1（天）、7（周）和28（月）。

    返回值:
        pd.DataFrame: 经过滚动统计处理后的DataFrame，包含原始数据和新增的滚动统计数据列。
    
    功能说明:
        - 此函数首先对原始DataFrame进行排序，并转换为更高效的numpy数组格式进行计算。
        - 根据参数'method'和'rolling_days'的指定，为不同的时间周期和统计方法（平均值或标准差）添加相应的滚动统计列。
        - 滚动统计是基于指定的'cycle'进行计算，例如，对于每小时的数据，会考虑过去几天内相同的小时数。
        - 计算结束后，会打印出执行时间，帮助用户了解数据处理过程的耗时。
    
    注意事项:
        - 输入的DataFrame应已按照'forecast_date'、'd_n'和'hour'进行排序。
        - 如果'rolling_days'列表中的某个元素或'method'字典中的某个键未正确指定，可能会影响函数的正确执行。
        - 计算滚动统计数据可能会因为缺失的初始数据而导致结果列的头部有NaN值。

    示例用法:
        >>> old_df = pd.DataFrame({
            'forecast_date': [...],
            'd_n': [...],
            'hour': [...],
            '风速_平均_100米_城市加权': [...],
            '风速_平均_100米_省内': [...]
        })
        >>> rolling_days = [1, 7, 28]
        >>> method = {'mean': [True, True, False], 'std': [True, False, True]}
        >>> cycle = 7
        >>> new_df = calculate_rolling_statistics(old_df, rolling_days, method, cycle)
    """
    print(f"Now is {datetime.datetime.now()}, start to calculate rolling statistics")
    start_time = time.time()
    df = old_df.copy()
    df = df.sort_values(by=['forecast_date','d_n','hour'])
    # Convert DataFrame to a dictionary of numpy arrays for faster calculations
    data_dict = {
        'hour': df['hour'].to_numpy(),
        'd_n': df['d_n'].to_numpy(),
        '风速_平均_100米_城市加权': df['风速_平均_100米_城市加权'].to_numpy().astype(float),
        '风速_平均_100米_省内': df['风速_平均_100米_省内'].to_numpy().astype(float),
    }

    # Preallocate arrays for results based on the number of rows in the original DataFrame
    num_rows = len(df)
    h_mean_city_weighted = np.full(num_rows, np.nan)
    h_std_city_weighted = np.full(num_rows, np.nan)
    h_mean_province = np.full(num_rows, np.nan)
    h_std_province = np.full(num_rows, np.nan)
    dn_mean_city_weighted = np.full(num_rows, np.nan)
    dn_std_city_weighted = np.full(num_rows, np.nan)
    dn_mean_province = np.full(num_rows, np.nan)
    dn_std_province = np.full(num_rows, np.nan)
    fdh_mean_city_weighted = np.full(num_rows, np.nan)
    fdh_std_city_weighted = np.full(num_rows, np.nan)
    fdh_mean_province = np.full(num_rows, np.nan)
    fdh_std_province = np.full(num_rows, np.nan)
    if method['mean'][0] is True or method['std'][0] is True:
        for index_i in range(num_rows):
            if data_dict['hour'][index_i] == 0:
                # Initialize lists to hold segments for calculations
                h_city_weighted_segments = []
                h_province_segments = []      
                # Example for accumulating data for segments:
                for point in range(cycle * rolling_days[0], -1, -1):
                    index = index_i - (point * 240)
                    A = max(index, 0)
                    B = min(A + 24, num_rows)
                    # Append data segments to lists
                    h_city_weighted_segments.extend(data_dict['风速_平均_100米_城市加权'][A:B])
                    h_province_segments.extend(data_dict['风速_平均_100米_省内'][A:B])
                # Calculate mean and std dev from the accumulated segments
                mean_city = np.mean(h_city_weighted_segments)
                std_city = np.std(h_city_weighted_segments)
                mean_prov = np.mean(h_province_segments)
                std_prov = np.std(h_province_segments)
                # Apply calculated values to the appropriate ranges in result arrays
                for i in range(24):
                    if index_i + i < num_rows:  # Ensure index is within bounds
                        h_mean_city_weighted[index_i + i] = mean_city
                        h_std_city_weighted[index_i + i] = std_city
                        h_mean_province[index_i + i] = mean_prov
                        h_std_province[index_i + i] = std_prov

    if method['mean'][1] is True or method['std'][1] is True:    
        for index_i in range(num_rows):                
            if data_dict['d_n'][index_i] == 1:
                dn_city_weighted_segments = []
                dn_province_segments = []
                for point in range(cycle * rolling_days[1], -1, -1):
                    index = index_i - (point * 240)
                    A = max(index, 0)
                    B = min(A + 24, num_rows)
                    # Append data segments to lists
                    dn_city_weighted_segments.extend(data_dict['风速_平均_100米_城市加权'][A:B])
                    dn_province_segments.extend(data_dict['风速_平均_100米_省内'][A:B])
                # Calculate mean and std dev from the accumulated segments
                mean_city = np.mean(dn_city_weighted_segments)
                std_city = np.std(dn_city_weighted_segments)
                mean_prov = np.mean(dn_province_segments)
                std_prov = np.std(dn_province_segments)
                for i in range(240):
                    if index_i + i < num_rows:  # Ensure index is within bounds
                        dn_mean_city_weighted[index_i + i] = mean_city
                        dn_std_city_weighted[index_i + i] = std_city
                        dn_mean_province[index_i + i] = mean_prov
                        dn_std_province[index_i + i] = std_prov
            
    if  method['mean'][2] is True or method['std'][2] is True: 
        for index_i in range(num_rows):           
            fdh_city_weighted_segments = []
            fdh_province_segments = []
            for point in range(cycle * rolling_days[2], -1, -1):
                index = index_i - (point * 240)
                A = max(index, 0)
                # Append data segments to lists
                fdh_city_weighted_segments.append(data_dict['风速_平均_100米_城市加权'][A])
                fdh_province_segments.append(data_dict['风速_平均_100米_省内'][A])
            # Calculate mean and std dev from the accumulated segments
            mean_city = np.mean(fdh_city_weighted_segments)
            std_city = np.std(fdh_city_weighted_segments)
            mean_prov = np.mean(fdh_province_segments)
            std_prov = np.std(fdh_province_segments)
            
            fdh_mean_city_weighted[index_i] = mean_city
            fdh_std_city_weighted[index_i] = std_city
            fdh_mean_province[index_i] = mean_prov
            fdh_std_province[index_i] = std_prov

    if method['mean'][0] is True:
        df['h_mean_city_weighted'] = h_mean_city_weighted
        df['h_mean_province'] = h_mean_province
    if method['std'][0] is True:
        df['h_std_city_weighted'] = h_std_city_weighted
        df['h_std_province'] = h_std_province
    if method['mean'][1] is True:
        df['dn_mean_city_weighted'] = dn_mean_city_weighted
        df['dn_mean_province'] = dn_mean_province
    if method['std'][1] is True:
        df['dn_std_city_weighted'] = dn_std_city_weighted
        df['dn_std_province'] = dn_std_province
    if method['mean'][2] is True:
        df['fdh_mean_city_weighted'] = fdh_mean_city_weighted
        df['fdh_mean_province'] = fdh_mean_province
    if method['std'][2] is True:
        df['fdh_std_city_weighted'] = fdh_std_city_weighted
        df['fdh_std_province'] = fdh_std_province
    # 记录结束时间
    end_time = time.time()
    print(f"Execution time: {end_time - start_time} seconds")
    return df
    #date_col = 'forecast_date'
    #col_to_process = ['风速_平均_100米_城市加权','风速_平均_100米_省内']
    #df[date_col] = pd.to_datetime(df[date_col])
    # for col in col_to_process:
    #     if method['mean'][0] is True:
    #     # Group by the necessary columns and calculate the rolling mean
    #         df[f'rolling_mean_{col}_fdh_{cycle}cycle'] = df.groupby(['forecast_date', 'd_n', 'hour'])[col] \
    #                                                .transform(lambda x: x.rolling(window=rolling_days[0]*cycle, min_periods=1).mean())
    #     if method['std'][0]  is True:
    #         df[f'rolling_std_{col}_fdh_{cycle}cycle'] = df.groupby(['forecast_date', 'd_n', 'hour'])[col] \
    #                                                .transform(lambda x: x.rolling(window=rolling_days[0]*cycle, min_periods=1).std())  
    #     if method['mean'][1] is True:
    #     # Group by the necessary columns and calculate the rolling mean
    #         df[f'rolling_mean_{col}_fd_{cycle}cycle'] = df.groupby(['forecast_date', 'd_n'])[col] \
    #                                                .transform(lambda x: x.rolling(window=rolling_days[1]*cycle, min_periods=1).mean())
    #     if method['std'][1]  is True:
    #         df[f'rolling_std_{col}_fd_{cycle}cycle'] = df.groupby(['forecast_date', 'd_n'])[col] \
    #                                                .transform(lambda x: x.rolling(window=rolling_days[1]*cycle, min_periods=1).std())       
    #         # 零点的fd的std均为0，用同['forecast_date', 'd_n']的std的均值填补
    #         group_std_mean = df.groupby(['forecast_date', 'd_n'])[f'rolling_std_{col}_fd_{cycle}cycle'].transform('mean')
    #         # 填补NaN值
    #         df[f'rolling_std_{col}_fd_{cycle}cycle'] = df[f'rolling_std_{col}_fd_{cycle}cycle'].fillna(group_std_mean)
    #     if method['mean'][2] is True:
    #     # Group by the necessary columns and calculate the rolling mean
    #         df[f'rolling_mean_{col}_fh_{cycle}cycle'] = df.groupby(['forecast_date', 'hour'])[col] \
    #                                                .transform(lambda x: x.rolling(window=rolling_days[2]*cycle, min_periods=1).mean())
    #     if method['std'][2]  is True:
    #         df[f'rolling_std_{col}_fh_{cycle}cycle'] = df.groupby(['forecast_date', 'hour'])[col] \
    #                                                .transform(lambda x: x.rolling(window=rolling_days[2]*cycle, min_periods=1).std())   
    # return df

def verify_data_continuity_and_clean(old_df):
    print(f"Now is {datetime.datetime.now()}, start to verify data continuity and clean")
    df = old_df.copy()
    # 转换forecast_date为datetime类型以防万一
    df['forecast_date'] = pd.to_datetime(df['forecast_date'])
    df = df.sort_values(by=['forecast_date', 'd_n', 'hour']).reset_index(drop=True)  # 确保数据按日期排序
    # 初始化检查
    error_dates_hours = set()  # 存储时段不连续的日期
    error_dates_dn = set()  # 存储d_n不连续的日期
    # 确定数据集中最后一个forecast_date
    last_date = df['forecast_date'].max()
    last_9_days = [last_date - pd.Timedelta(days=i) for i in range(9)]  # 最后9天的日期列表
    anomalies_last_days = {}  # 存储最后9天d_n值异常的日期
    
    # 第一阶段：检查小时和d_n的连续性
    for (forecast_date, d_n), group in df.groupby(['forecast_date', 'd_n']):
        hours = group['hour'].tolist()
        if hours != list(range(24)):  # 检查是否连续
            error_dates_hours.add(forecast_date)
    # 删除hour不连续的数据
    if error_dates_hours:
        df = df[~df['forecast_date'].isin(error_dates_hours)]
    # 第二阶段：检查每个forecast_date的d_n连续性
    for forecast_date, group in df.groupby('forecast_date'):
        dns = group['d_n'].unique().tolist()
        expected_dns = list(range(1, 11))  # 默认情况下，期望的d_n范围是1到10
        # 因为功率数据是实时数据，因此如果我们是实时获取数据集，那么数据集最后9天的d_n会依次缺少1天。最后一天会只有d_n=1的数据。因此在数据集forecast_date最后九天时，我们的逻辑需要判断这个变化
        # 如果是最后9天中的一天，调整期望的d_n范围
        #if forecast_date in last_9_days:
        #    days_before_end = (last_date - forecast_date).days
        #    expected_dns = list(range(1, days_before_end+2))  # 调整为最后几天应有的d_n范围
        if forecast_date in last_9_days:
            if set(dns) != set(expected_dns):
                anomalies_last_days[forecast_date] = dns  # 记录异常的d_n值
        elif dns != expected_dns:
            error_dates_dn.add(forecast_date)
    # 删除d_n不连续的数据
    if error_dates_dn:
        df = df[~df['forecast_date'].isin(error_dates_dn)]
    if anomalies_last_days:
        print(f"D_n anomalies in the last 9 days: {anomalies_last_days}")
    # 输出结果和返回清理后的DataFrame
    if error_dates_hours or error_dates_dn:
        error_dates_hours = sorted(error_dates_hours)
        error_dates_dn = sorted(error_dates_dn)
        print(f"Removed data for the following dates due to hour errors: {error_dates_hours}")
        print(f"Removed data for the following dates due to d_n errors: {error_dates_dn}")
        return df.reset_index(drop=True)
    else:
        print("No errors found. Data is continuous and complete.")
        return df.reset_index(drop=True)
        
def add_specific_rollingLag_features(df, max_hour_lag, max_dn_lag, max_forecast_day_lag, hour_gap=1, dn_gap=24, day_gap=240):
    print(f"Now is {datetime.datetime.now()}, start to add specific rolling lag features")
    # 确保DataFrame是按期望的顺序排序
    new_df = df.copy()
    new_df = new_df.sort_values(['forecast_date', 'd_n', 'hour'])
    new_df = new_df.reset_index(drop=True)
    print(f"hour gap is {hour_gap}, dn gap is {dn_gap}, day gap is {day_gap}, if they are not meet your expectation, please change them")
    # 对每个需要滞后的列
    for col in [col for col in new_df.columns if 'rolling' in col]:
        # 处理每个小时的滞后
        for lag in range(1, max_hour_lag + 1):
            new_df[f'{col}_lag_{lag}h'] = new_df[col].shift(lag * hour_gap)
        # 处理每个d_n的滞后
        for lag in range(1, max_dn_lag + 1):
            new_df[f'{col}_lag_{lag}dn'] = new_df[col].shift(lag * dn_gap)  # 24代表d_n的周期
        # 处理每个预测日的滞后
        for lag in range(1, max_forecast_day_lag + 1):
            new_df[f'{col}_lag_{lag}fd'] = new_df[col].shift(lag * day_gap)  # 240代表forecast_date的周期

    return new_df.reset_index(drop=True)

def add_specific_Lag_features(df, max_hour_lag, max_dn_lag, max_forecast_day_lag, hour_gap=1, dn_gap=24, day_gap=240):
    print(f"Now is {datetime.datetime.now()}, start to add specific lag features")
    # 确保DataFrame是按期望的顺序排序
    new_df = df.copy()
    new_df = new_df.sort_values(['forecast_date', 'd_n', 'hour'])
    new_df['info_date'] = pd.to_datetime(new_df['info_date'])
    new_df = new_df.reset_index(drop=True)
    print(f"hour gap is {hour_gap}, dn gap is {dn_gap}, day gap is {day_gap}, if they are not meet your expectation, please change them")
    # 对每个需要滞后的列
    for col in [col for col in new_df.columns if '风速' in col and 'rolling' not in col and 'lag' not in col]:
        # 处理每个小时的滞后
        for lag in range(1, max_hour_lag + 1):
            new_df[f'{col}_lag_{lag}h'] = new_df[col].shift(lag * hour_gap)
        # 处理每个d_n的滞后
        for lag in range(1, max_dn_lag + 1):
            new_df[f'{col}_lag_{lag}dn'] = new_df[col].shift(lag * dn_gap)  # 24代表d_n的周期
        # 处理每个预测日的滞后
        for lag in range(1, max_forecast_day_lag + 1):
            new_df[f'{col}_lag_{lag}fd'] = new_df[col].shift(lag * day_gap)  # 240代表forecast_date的周期
    # 基于info_date将前一天的y值映射到新列
    # 利用了Pandas的批量操作而不是逐行处理。这里的关键改进是创建了一个字典 previous_y_cols 来一次性收集每一列的值，然后将这些值批量添加到原始的DataFrame中，从而避免了对DataFrame的逐行迭代和修改。
    # previous_y_cols = {f'prev_y_{i+1}': [] for i in range(24)}  # 为前一天的每个y值创建一个空列
    # # 填充这些新列
    # for i in range(len(new_df)):
    #     current_date = new_df.at[i, 'info_date']
    #     previous_date = current_date - pd.Timedelta(days=1)
    #     previous_day_rows = new_df[new_df['info_date'] == previous_date].copy()
    #     previous_day_y = previous_day_rows['y'].drop_duplicates()
    #     # 从previous_day_rows提取y值
    #     y_values = previous_day_y.tolist() + [None] * (24 - len(previous_day_rows))  # 如果不足24个，用None填充
    #     for j, val in enumerate(y_values):
    #         previous_y_cols[f'prev_y_{j+1}'].append(val)
    # # 将新列添加到原始DataFrame中
    # for col, values in previous_y_cols.items():
    #     new_df[col] = values
    new_df = new_df.sort_values(['forecast_date', 'd_n', 'hour'])
    return new_df.reset_index(drop=True)

def add_lag_power_data(df, mean_lag, std_lag):
    print(f"Now is {datetime.datetime.now()}, start to add lag power data features")
    start_time = time.time()
    new_df = df.copy()
    new_df['info_date'] = pd.to_datetime(new_df['info_date'])
    new_df['forecast_date'] = pd.to_datetime(new_df['forecast_date'])
    new_df.sort_values(['forecast_date', 'd_n', 'hour'], inplace=True)
    len_df = len(new_df)
    
    previous_y_cols = {f'prev_y_{i + 1}': np.full(len_df, np.nan) for i in range(24)}

    mean_values = [np.nan] * len_df  # Initialize with NaNs
    std_values = [np.nan] * len_df  
    # Convert to numpy arrays for faster indexing and computations
    data_dict = {
        'info_date': new_df['info_date'].values,
        'y': new_df['y'].values,
        'hour': new_df['hour'].values,
        'forecast_date': new_df['forecast_date'].values
    }
    unique_dates = new_df['info_date'].unique()
    unique_forecastDate = new_df['forecast_date'].unique()
    unique_dates_np = np.unique(data_dict['info_date'])
    unique_forecastDate_np = np.unique(data_dict['forecast_date'])
    
    for foreDate in unique_forecastDate_np:
        # 假设forecast_date=0101，info_date=0102-0111，那么y的滞后1天的添加是0101-1天即1231的y值.所以我们先查找到info_date=1231的y值，然后将这个y值添加到所有forecast_date=0101的行中
        previous_date = foreDate - np.timedelta64(1, 'D')
        mask = (data_dict['info_date'] == previous_date)
        # Check if any data exists for the previous day
        if np.any(mask):
            hours = data_dict['hour'][mask] # info_date=1231的所有小时
            unique_hours, indices = np.unique(hours, return_index=True) # info_date=1231的所有小时对应的index
            # Check if there is a complete set of hours (0-23) for the previous day
            if np.array_equal(unique_hours, np.arange(24)):
                sorted_indices = np.sort(indices)[:24]  # Take the first set if there's more than one
                for j, hour_idx in enumerate(sorted_indices):
                    y_val = data_dict['y'][mask][hour_idx] #info_date=1231的每个小时对应的y的值
                    date_indices = np.where(data_dict['forecast_date'] == foreDate)[0] #对应forecast_date=0101的所有的index
                    for date_index in date_indices:
                        previous_y_cols[f'prev_y_{j + 1}'][date_index] = y_val
    for col, values in previous_y_cols.items():
         new_df[col] = values

    if mean_lag is not False:
        # 给所有forecast_date=0101的行，添加info_date=[1231-mean_lag:1231]的y的均值
        date_to_mean_value = {}
        for cur_date in unique_forecastDate:
            lag_date = cur_date - pd.Timedelta(days=mean_lag)
            # 注意不包含cur_date，即当前forecast_date=0101的y的数据，因为当天你取不到
            valid_data = new_df[(new_df['info_date'] >= lag_date) & (new_df['info_date'] < cur_date)]
            # Compute the mean for the selected data
            date_to_mean_value[cur_date] = valid_data['y'].mean() if not valid_data.empty else np.nan
        
        # Map the computed means to each row in the DataFrame based on its info_date
        new_df['lagged_mean_y'] = new_df['forecast_date'].map(date_to_mean_value)
    
    if std_lag is not False:
        date_to_std_value = {}
        for cur_date in unique_forecastDate:
            lag_date = cur_date - pd.Timedelta(days=std_lag)
            # 注意不包含cur_date，即当前forecast_date=0101的y的数据，因为当天你取不到
            valid_data = new_df[(new_df['info_date'] >= lag_date) & (new_df['info_date'] < cur_date)]
            # Compute the mean for the selected data
            date_to_std_value[cur_date] = valid_data['y'].std() if not valid_data.empty else np.nan
        
        # Map the computed means to each row in the DataFrame based on its info_date
        new_df['lagged_std_y'] = new_df['forecast_date'].map(date_to_std_value)
    # Update the DataFrame with the new columns
    end_time = time.time()
    print(f"Execution time: {end_time - start_time} seconds")
    return new_df.reset_index(drop=True)

def rename_all_resouces(df):
    print(f"Now is {datetime.datetime.now()}, going to combine all resources data")
    new_df = df.copy()
    # Drop columns where all values are missing
    df_cleaned = new_df.dropna(axis=1, how='all')
    # Split the dataset based on d_n values
    df_d_n_less_than_10 = df_cleaned[df_cleaned['d_n'] < 10]
    df_d_n_greater_equal_10 = df_cleaned[df_cleaned['d_n'] >= 10]
    # Renaming wind speed columns to unify them for both datasets
    # We'll use a generic naming convention: 'Wind_Speed_City' and 'Wind_Speed_Province'
    def rename_columns(df):
        new_col_names = {}
        for col in df.columns:
            if '风速' in col:
                if '城市加权' in col:
                    new_col_names[col] = '风速_平均_100米_城市加权'
                elif '省内' in col:
                    new_col_names[col] = '风速_平均_100米_省内'
                elif '经纬度加权' in col:
                    new_col_names[col] = '风速_平均_100米_经纬度加权'
        df = df.rename(columns=new_col_names)
        return df
    df_d_n_less_than_10_renamed = rename_columns(df_d_n_less_than_10)
    df_d_n_greater_equal_10_renamed = rename_columns(df_d_n_greater_equal_10)
    
    df_d_n_less_than_10_renamed = df_d_n_less_than_10_renamed.reset_index(drop=True)
    df_d_n_greater_equal_10_renamed = df_d_n_greater_equal_10_renamed.reset_index(drop=True)
    
    df_d_n_less_than_10_renamed = df_d_n_less_than_10_renamed.dropna(axis=1, how='all')
    df_d_n_greater_equal_10_renamed = df_d_n_greater_equal_10_renamed.dropna(axis=1, how='all')

    input_df = pd.concat([df_d_n_less_than_10_renamed, df_d_n_greater_equal_10_renamed], axis=0)
    input_df.to_csv('input_merge_df_tendays.csv', index=False)    
    return input_df

def add_time_cube_features(df):
    print(f"Now is {datetime.datetime.now()}, start to add time and cube features")
    train_df = df.copy()
    df_sorted = train_df.sort_values(by=['forecast_date','d_n'])
    # 重置索引，丢弃旧的索引
    train_df = df_sorted.reset_index(drop=True)
    # 删除所有值均为NaN的列
    train_df = train_df.dropna(axis=1, how='all')
    # 将清理后的数据保存到CSV文件
    #train_df.to_csv(file_path, index=False)
    #添加24节气one hot 变量
    train_df = jieqi.jieqi_one_hot(train_df)
            
    def convert_time_to_cossin(df):
        # 确保 'info_date' 列是日期时间类型
        df['info_date'] = pd.to_datetime(df['info_date'], errors='coerce')
        
        # 计算正弦和余弦值
        df['sin_hour'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['cos_hour'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['sin_day_of_year'] = np.sin(2 * np.pi * df['info_date'].dt.day_of_year / 365)
        df['cos_day_of_year'] = np.cos(2 * np.pi * df['info_date'].dt.day_of_year / 365)
        return df
    
    train_df['hour'] = pd.to_datetime(train_df['time_24']).dt.hour
    train_df = convert_time_to_cossin(train_df)
    train_df = FeatureMaker.feature_cube(train_df)
    train_df = train_df.drop(columns=['time_24'])
    train_df = train_df.sort_values(['forecast_date', 'd_n', 'hour'])
    return train_df

def add_features_from_bestParams(df, best_params,pred_n_end):
    print(f"Now is {datetime.datetime.now()}, start to add features from best_params")
    train_df_in_function = df.copy()
    print(f"before add_features_from_bestParams, our unique d_n in train_df_in_function is {train_df_in_function['d_n'].unique()}")
    # 使用 best_params 中的参数
    cube = best_params.get('cube', False)  # 提供默认值以防止 KeyError    
    # 组装 rolling_days 和 method 字典
    one_rolling_days = [
        best_params.get('one_rolling_daysA', 7),
        best_params.get('one_rolling_daysB', 7),
        best_params.get('one_rolling_daysC', 7)
    ]
    one_method = {
        'mean': [
            best_params.get('one_mean_0', True),
            best_params.get('one_mean_1', True),
            best_params.get('one_mean_2', True)
        ],
        'std': [
            best_params.get('one_std_0', True),
            best_params.get('one_std_1', True),
            best_params.get('one_std_2', True)
        ]
    }
    # 重复上述步骤，为 seven_rolling_days 和 twentyeight_rolling_days
    seven_rolling_days = [
        best_params.get('seven_rolling_daysA', 7),
        best_params.get('seven_rolling_daysB', 7),
        best_params.get('seven_rolling_daysC', 7)
    ]
    seven_method = {
        'mean': [
            best_params.get('seven_mean_0', True),
            best_params.get('seven_mean_1', True),
            best_params.get('seven_mean_2', True)
        ],
        'std': [
            best_params.get('seven_std_0', True),
            best_params.get('seven_std_1', True),
            best_params.get('seven_std_2', True)
        ]
    }
    
    twentyeight_rolling_days = [
        best_params.get('twentyeight_rolling_daysA', 7),
        best_params.get('twentyeight_rolling_daysB', 7),
        best_params.get('twentyeight_rolling_daysC', 7)
    ]
    twentyeight_method = {
        'mean': [
            best_params.get('twentyeight_mean_0', True),
            best_params.get('twentyeight_mean_1', True),
            best_params.get('twentyeight_mean_2', True)
        ],
        'std': [
            best_params.get('twentyeight_std_0', True),
            best_params.get('twentyeight_std_1', True),
            best_params.get('twentyeight_std_2', True)
        ]
    }
    # 组装其他参数
    max_rollingHour_lag = best_params.get('max_rollingHour_lag', 1)
    max_rollingDn_lag = best_params.get('max_rollingDn_lag', 1)
    max_rollingForecastday_lag = best_params.get('max_rollingForecastday_lag', 1)
    max_Hour_lag = best_params.get('max_Hour_lag', 1)
    max_Dn_lag = best_params.get('max_Dn_lag', 1)
    max_Forecastday_lag = best_params.get('max_Forecastday_lag', 1)
    power_mean_lag = best_params.get('power_mean_lag', 1)
    power_std_lag = best_params.get('power_std_lag', 1)
    
    if cube == False:
        #剔除掉所有变量名里包含‘立方’的列
        columns_without_cube = [col for col in train_df_in_function.columns if '立方' not in col]
        train_df_in_function = train_df_in_function[columns_without_cube]
    print("clean_dataframe清理前的DataFrame信息:")
    print(train_df_in_function['forecast_date'].tail(5))
    train_df_in_function = tfe.clean_dataframe(train_df_in_function)    
    print("clean_dataframe清理后的DataFrame信息:")
    print(train_df_in_function['forecast_date'].tail(5))
    train_df_in_function = tfe.verify_data_continuity_and_clean(old_df=train_df_in_function,how_much_dn=pred_n_end,how_much_hour=24)
    # 天级别添加滚动统计指标    
    train_df_in_function = tfe.calculate_rolling_statistics(old_df=train_df_in_function, rolling_days=one_rolling_days, method=one_method, cycle=1, dn_num=pred_n_end, hour_num=24)
    # 周期为7天的滚动统计指标
    train_df_in_function = tfe.calculate_rolling_statistics(old_df=train_df_in_function, rolling_days=seven_rolling_days, method=seven_method, cycle=7, dn_num=pred_n_end, hour_num=24)
    # 周期为28天的滚动统计指标
    train_df_in_function = tfe.calculate_rolling_statistics(old_df=train_df_in_function, rolling_days=twentyeight_rolling_days, method=twentyeight_method, cycle=28, dn_num=pred_n_end, hour_num=24)
    # 检测数据集在时间上的连续性，并清理数据集，因为我们之后会用到的时间滞后特征是以数据集的index为轴进行计算的，所以这一步很重要
    # train_df_in_function = verify_data_continuity_and_clean(old_df=train_df_in_function)，为节约时间，已将这段代码上移到tuning函数
    # 以forecast_date，d_n, hour为索引，添加额外的特征
    train_df_in_function = tfe.add_specific_rollingLag_features(df=train_df_in_function, max_hour_lag=max_rollingHour_lag, max_dn_lag=max_rollingDn_lag, max_forecast_day_lag=max_rollingForecastday_lag, day_gap=24*pred_n_end)
    train_df_in_function = tfe.add_specific_Lag_features(df=train_df_in_function, max_hour_lag=max_Hour_lag, max_dn_lag=max_Dn_lag, max_forecast_day_lag=max_Forecastday_lag, day_gap=24*pred_n_end)
    train_df_in_function = tfe.add_lag_power_data(train_df_in_function, mean_lag=power_mean_lag, std_lag=power_std_lag)
    #剔除掉train_df里全列都为缺失值的列
    #train_df_in_function = train_df_in_function.dropna(axis=1, how='all')
    print("add_features_from_bestParams清理后的DataFrame信息:")
    print(train_df_in_function['forecast_date'].tail(5))
    print(f"after add_features_from_bestParams, our unique d_n in train_df_in_function is {train_df_in_function['d_n'].unique()}")
    return train_df_in_function

def generate_model_params_from_best(best_params):
    # print现在的时间
    print(f"Now is {datetime.datetime.now()}, going to generate model params from best_params.")
    # 构建实际的模型参数字典
    lgb_params = {
        'max_depth': best_params.get('max_depth', 10),
        'learning_rate': best_params.get('learning_rate', 0.1),
        'num_iterations': best_params.get('num_iterations', 200),
        'min_child_samples': best_params.get('min_child_samples', 20),
        'verbose': best_params.get('verbose', -1),
        'min_split_gain': best_params.get('min_split_gain', 0.01),
        'bagging_fraction': best_params.get('bagging_fraction', 0.8),
        'bagging_freq': best_params.get('bagging_freq', 5),
        'feature_fraction': best_params.get('feature_fraction', 0.8),
        'lambda_l1': best_params.get('lambda_l1', 0.01),
        'lambda_l2': best_params.get('lambda_l2', 0.01),
        'num_threads': best_params.get('num_threads', 1),
        'objective': best_params.get('objective', 'regression'),
        'metric': best_params.get('metric', 'mse'),
        'boosting_type': best_params.get('boosting_type', 'gbdt'),
        'num_leaves': best_params.get('num_leaves', 31),  # default value
    }

    # 在理想的情况下，即完全二叉树中，每个节点都有两个子节点。在这种情况下，树的每一层的节点数都是前一层节点数的两倍。
    if 2 ** lgb_params['max_depth'] < lgb_params['num_leaves']:
        lgb_params['num_leaves'] = 2 ** lgb_params['max_depth']
    
    if lgb_params['boosting_type'] == 'goss':
        # 如果是 GOSS，则移除 bagging 参数
        lgb_params.pop('bagging_fraction', None)
        lgb_params.pop('bagging_freq', None)
        # 添加 GOSS 特有的参数
        lgb_params['top_rate'] = best_params.get('top_rate', 0.2)
        lgb_params['other_rate'] = best_params.get('other_rate', 0.1)

    if lgb_params['boosting_type'] == 'dart':
        # 如果是 DART，则添加 DART 特有的参数
        lgb_params['drop_rate'] = best_params.get('drop_rate', 0.1)
        lgb_params['skip_drop'] = best_params.get('skip_drop', 0.5)
        lgb_params['max_drop'] = best_params.get('max_drop', 50)

    return lgb_params

def parse_d_n(value):
    if value.isdigit():  # 检查是否为数字
        if 1 <= int(value) <= 10:
            return int(value)  # 返回整数类型
        else:
            raise argparse.ArgumentTypeError("--d_n must be an integer between 1-10")
    if value.lower() == 'mean':  # 检查字符串是否表示布尔值False
        return 'mean'  # 返回布尔类型
    if value.lower() == 'overlap_10': 
        return 'overlap_10'  
    if value.lower() == 'overlap':  
        return 'overlap'  
    raise argparse.ArgumentTypeError("--d_n must be an integer between 1-10, overlap_10, overlap or mean")

if __name__ == "__main__":
    env["lru_cache_maxsize"] = 0
    env["mysql_disk_cache"] = False
    # 计算参数来源:parser传参，excel配置文件
    parser = argparse.ArgumentParser(description='params')
    parser.add_argument('--query_datetime', type=str, default=None, help='格式应该像2023-12-01 00:00:00，如果不输入，默认是当前时间')
    parser.add_argument('--d_n', type=parse_d_n, help="输入1-10的d_n，代表模型会给与d_n两倍的权重，其他d_n为一倍的权重。输入mean，代表模型均等对待各个d_n，输入overlap或者overlap_10，模型会从最小的d_n开始以一倍依次递增到最大的d_n两倍的权重，但是overlap_10会在训练阶段设置验证集为训练集里d_n=10的子集")
    parser.add_argument('--region', type=str, help='region：[安徽，甘肃，江西，辽宁，蒙西，山东，山西]')
    parser.add_argument('--mode', type=str, default=None, help='train，backtest or predict，train模式下会对指定日期进行train，backtest会对指定日期预测，predict会对今天进行预测')
    parser.add_argument('--pred_n_end', type=int, default=10, help='目前模型预测d-10和d-15是分离的两个模型')
    args = parser.parse_args()
    # 检查 query_datetime 是否未设置，相应设置时间和模式
    if args.query_datetime is None:
        print("query_datetime is not set, use current time as query_datetime")
        args.query_datetime = datetime.datetime.now().date().strftime("%Y-%m-%d 00:00:00")
    # 整理成字典
    args_dict = args.__dict__
    # region：[安徽，甘肃，江西，辽宁，蒙西，山东，山西]
    region = args_dict['region']
    mode = args_dict['mode']
    query_datetime = args_dict['query_datetime']
    query_datetime = datetime.datetime.strptime(query_datetime, "%Y-%m-%d %H:%M:%S")
    query_datetime = query_datetime.strftime("%Y-%m-%d 00:00:00")
    # query_datetime = "2024-03-24 00:00:00"
    d_n = args_dict['d_n']
    pred_n_start = 1
    pred_n_end = args_dict['pred_n_end']
    # 彻底删除缓存
    import shutil
    try:
        shutil.rmtree('/home/lambda/lyuhong/auto_data/tests/.cache')
    except:
        print('no cache')
    
    print(f"根据args参数，预测省份为{region}，mode为{mode}，query_datetime为{query_datetime}，d_n为{d_n}，pred_n_end为{pred_n_end}")
    if mode == 'predict':
        print(f"Predict mode is selected, query_datetime is today: {query_datetime}")
    elif mode == 'train':
        print(f"Train mode is selected, query_datetime is: {query_datetime}")
    elif mode == 'backtest':
        print(f"Backtest mode is selected, query_datetime is: {query_datetime}")
    else:
        raise ValueError("mode must be train, backtest or predict")
    
    name = f"{region}中长期dn{d_n}"
    weather_file = f"天气特征配置_ec中长期_{region}"
    n_day = 600 #回测的时候这个参数是730，实际预测的时候可以缩短到500甚至更短
    test_days = 10 #验证集天数
    forecast_target = 2 #1日前2实际
    forecast_type = 1   #1风电2光伏3水电
    drift_day = 1 #看forecast_data能不能取到前一天的数据
    if forecast_target == 1:
        forecastType = '日前'
    else:
        forecastType = '实际'
    if forecast_type == 1:
        target = '风'
    elif forecast_type == 2:
        target = '光'
    else:
        target = '水'
    #query_datetime = (datetime.datetime.now()).strftime("%Y-%m-%d %H:%M:%S") #预测时间，默认是运行时间
    #query_datetime = "2024-02-28 00:00:00" 
    print(f"query_datetime is {query_datetime}")
    name = f"{name}{target}{forecastType}d_n{pred_n_start}to{pred_n_end}"
    local_path = os.getcwd()
    local_path = local_path + f"/{region}longterm_0520_lightGBMmodel_dn{d_n}_pred_n_end{pred_n_end}"
    if mode == 'backtest':
        local_path = local_path + f"_backtest"
    local_path = os.path.expanduser(local_path)
    # 检查有没有这个路径，没有就创建
    if not os.path.exists(local_path):
        os.makedirs(local_path)
    file_path = f"{local_path}/{name}_{pd.to_datetime(query_datetime).date()}_train_df.csv"
    train_drop_columns = ['source', 'pred_type', 'forecast_date', 'info_date','y']
    train_df = LongtermXGBDataloader.prepare_all_data(query_datetime=query_datetime, pred_start_date=query_datetime, pred_end_date=query_datetime, pred_n_end=pred_n_end, forecast_type=forecast_type, forecast_target=forecast_target, region=region, n_day=n_day, weather_file=weather_file,file_path=file_path,load_if_exist=False)
    
    if forecast_target == 2:
        DDL_date = pd.to_datetime(query_datetime)
        # 假设DDL_date是2023-12-31 00:00:00
        train_df['info_date'] = pd.to_datetime(train_df['info_date'])
        train_df['forecast_date'] = pd.to_datetime(train_df['forecast_date'])
        # 你无法拿到forecast_date=2023-12-30 00:00:00之后的任何数据
        train_df = train_df[train_df['forecast_date'] < DDL_date].copy()
        train_df = train_df.reset_index(drop=True)
        # 你无法拿到info_date=2023-12-30 00:00:00之后的实际功率数据
        train_df.loc[train_df['info_date'] >= DDL_date, 'y'] = np.nan
        print(f"模型训练目标为实际功率, 因此数据集任何数据不得大于 forecast_date {DDL_date}")
        print(f"检测 info_date {DDL_date}之后, y是否等于nan")
        print('------------------------------------------')
        print(train_df.loc[train_df['info_date'] >= DDL_date, 'y'])
        print('------------------------------------------')
        # 检查最后十个独特的 info_date
        last_unique_info_dates = train_df['info_date'].drop_duplicates().sort_values().tail(10)
        # 输出这些日期并检查是否有超过DDL_date的情况
        print("最后十个独特的info_date:", last_unique_info_dates)
        last_unique_forecast_dates = train_df['forecast_date'].drop_duplicates().sort_values().tail(10)
        # 输出这些日期并检查是否有超过DDL_date的情况
        print("最后十个独特的forecast_date:", last_unique_forecast_dates)
        # 检查日期是否连续,注意expected_dates不包含DDL_date
        expected_dates = [DDL_date - pd.Timedelta(days=x) for x in range(2, 12)]
        missing_dates = [date for date in expected_dates if date not in last_unique_forecast_dates.values]
        if missing_dates:
            print("警报！缺失的forecast日期:", missing_dates)
        else:
            print("最后十个日期连续，没有缺失值。")
    elif forecast_target == 1:
        DDL_date = pd.to_datetime(query_datetime) + pd.Timedelta(days=1)
        # 假设query_datetime是2023-12-31 00:00:00，DDL_date是2024-01-01 00:00:00
        # 2023-12-31时最新数据我能拿到1月1日的日前功率数据
        # 你无法拿到forecast_date=2023-12-31 00:00:00之后的任何数据
        train_df = train_df[train_df['forecast_date'] <= query_datetime].copy()
        # 你无法拿到info_date=2024-01-01 00:00:00之后的日前功率数据
        train_df.loc[train_df['info_date'] > DDL_date, 'y'] = np.nan
        print(f"模型训练目标为日前功率, 因此数据集任何数据不得大于等于forecast_date {DDL_date}")
        # 检查最后十个独特的 info_date
        last_unique_info_dates = train_df['info_date'].drop_duplicates().sort_values().tail(10)
        # 输出这些日期并检查是否有超过DDL_date的情况
        print("最后十个独特的info_date:", last_unique_info_dates)
        last_unique_forecast_dates = train_df['forecast_date'].drop_duplicates().sort_values().tail(10)
        # 输出这些日期并检查是否有超过DDL_date的情况
        print("最后十个独特的forecast_date:", last_unique_forecast_dates)
        # 检查日期是否连续,注意expected_dates包含DDL_date
        expected_dates = [DDL_date - timedelta(days=x) for x in range(0, 10)]
        missing_dates = [date for date in expected_dates if date not in last_unique_info_dates.values]
        if missing_dates:
            print("警报！缺失的info日期:", missing_dates)
        else:
            print("最后十个日期连续，没有缺失值。")
    else:
        print("forecast_target should be 1 or 2")
        raise ValueError
    
    test_train_df_path = f"{local_path}/{name}_before_train_df.csv"
    #train_df.to_csv(f"{test_train_df_path}", index=False)
    # 将train_start_date修改为当前日期减去test_days+drift_day天
    # 加drift_day天是因为功率数据可能有drift_day天的滞后
    train_start_date = (pd.to_datetime(query_datetime) - pd.Timedelta(days=test_days+drift_day)).date()
    train_start_date = pd.to_datetime(train_start_date)
    
    storage_name = f"20240520_lightGBM_dn{d_n}_dn{pred_n_end}"
    print(f"our storage database for optuna is {storage_name}")
    tendays_LSTM = LongtermAlgorithm(train_df=train_df, 
                                     forecast_type=forecast_type, 
                                     name=name, 
                                     train_start_date=train_start_date, 
                                     local_path = local_path, 
                                     train_drop_columns=train_drop_columns,
                                     storage_name=storage_name, 
                                     test_days=test_days, 
                                     region=region, 
                                     weather_file=weather_file,
                                     forecast_target=forecast_target,
                                     drift_day=drift_day,d_n=d_n,pred_n_end=pred_n_end)
    
    forecast_date = pd.to_datetime(query_datetime).date()
    
    if mode == 'predict':
        tendays_LSTM.predict(forecast_date=forecast_date)
        # try:
        #     # 尝试进行预测
        #     tendays_LSTM.predict(forecast_date=forecast_date)
        # except Exception as e:  # 专门捕获找不到study的异常
        #     print(f"Error during prediction: {e}")
        #     # 仅当未找到study时开始调整过程
        #     dict_result = tendays_LSTM.tuning()    
        #     tendays_LSTM.predict(forecast_date=forecast_date, fix_output=True, save_model=False, load_model=False)
        share_file_path = f"{BASE_DIR}/兰木达共享文件/功率预测/王律闳/{region}_dn{d_n}_pred_n_end{pred_n_end}"
        today = forecast_date
        today_str = today.strftime("%Y%m%d")
        share_file_path = share_file_path + "/" + today_str
        print(f"predict finished, share_file_path is {share_file_path}")
    
    elif mode == 'train':
        dict_result = tendays_LSTM.tuning() 
        share_file_path = f"{BASE_DIR}/兰木达共享文件/功率预测/王律闳/backtest/{region}_dn{d_n}_pred_n_end{pred_n_end}"
        print(f"train finished, share_file_path is {share_file_path}")
    elif mode == 'backtest':
        tendays_LSTM.predict(forecast_date=forecast_date)
        share_file_path = f"{BASE_DIR}/兰木达共享文件/功率预测/王律闳/backtest/{region}_dn{d_n}_pred_n_end{pred_n_end}"
        print(f"backtest finished, share_file_path is {share_file_path}")
    else:
        print("please input correct mode")

    if not os.path.exists(share_file_path):
        print("no such path, make it")
        os.makedirs(share_file_path)    
    print(f"local_path is {local_path}, share_file_path is {share_file_path}")
    #将local_path整个文件夹复制到共享文件夹
    ensure_directory_exists(local_path)
    ensure_directory_exists(share_file_path)
    shutil.copytree(local_path, share_file_path, dirs_exist_ok=True)
    if mode == 'predict':
        shutil.rmtree(local_path)
        print(f"local_path {local_path} has been removed")
        print(f"data transfer for predict finished, share_file_path is {share_file_path}")
        
        
    
    