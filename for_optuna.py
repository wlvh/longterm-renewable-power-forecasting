# -*- coding: utf-8 -*-
'''
 # @ Author: Lyuhong
 # @ Create Time: 2024-04-11 14:52:59
 # @ Modified by: Lyuhong
 # @ Modified time: 2024-05-07 14:53:11
 # @ Description: # -*- coding: utf-8 -*-
 '''
import optuna
from optuna.storages import RDBStorage
import pandas as pd

def reset_study_if_incomplete(storage_name, study_name, direction=None):
    """
    目的：尝试load study，如果失败则create一个新的study
    """
    if direction == None:
        raise ValueError("Please specify the direction of the optimization ('minimize' or 'maximize').")
    storage = RDBStorage(storage_name)
    
    # Attempt to load the existing study
    try:
        study = optuna.load_study(study_name=study_name, storage=storage)
    except KeyError:
        print("the study does not exist, simply create a new one")
        study = optuna.create_study(study_name=study_name, direction=direction, storage=storage)
        return study

    # Check if the study has trials but none have completed
    trials = study.get_trials()
    completed_trials = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])

    if trials and not completed_trials:
        # If there are trials but none have completed, delete and recreate the study
        print(f"Study '{study_name}' has trials but none have completed. Deleting and recreating the study.")
        optuna.delete_study(study_name=study_name, storage=storage)
        study = optuna.create_study(study_name=study_name, direction=direction, storage=storage)
    else:
        print(f"Study '{study_name}' is either new or has completed trials. Continuing with the existing study.")

    return study

def find_correct_study_name(end_date, storage, study_name=None,n_predate=None):
    """
    通过replace end_date的方式寻找过去5天内存在并有完成试验的study的名称。

    参数:
    - end_date: 结束日期，datetime.datetime 对象
    - n_predate: 过去的天数，int
    - storage: optuna存储位置
    - study_name: study名称，由外界输入，string

    返回:
    - string: 合法的study名称，如果存在
    - 抛出错误：如果找不到合法的study
    """
    all_study_summaries = optuna.study.get_all_study_summaries(storage)
    all_study_names = [summary.study_name for summary in all_study_summaries]
    print(f"for end_date {end_date} and study {study_name}, all study names are {all_study_names}")
    end_date_str = str(end_date)
    # range从1开始是假设你无法用当天的训练结果来进行当天的训练
    if n_predate is None:
        n_predate = 1
    for i in range(n_predate, 5+n_predate):
        #这里需要新设一个day_lag=n_predate+i，因为end_date是当天的日期
        study_date = (end_date - pd.Timedelta(days=i)).strftime('%Y-%m-%d %H:%M:%S')
        study_date_str = str(study_date)
        study_name_old = study_name.replace(end_date_str, study_date_str)
        print(f"going to load study {study_name_old} for our train date {end_date}")
        if study_name_old in all_study_names:
            try:
                print(f"Trying to load study {study_name_old} for extracting best trial params.")
                study = optuna.load_study(study_name=study_name_old, storage=storage)
                if any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
                    return study_name_old
                else:
                    raise ValueError(f"Study {study_name_old} exists but has no completed trials.")
            except optuna.exceptions.OptunaError as e:
                raise ValueError(f"Error loading study {study_name_old}: {str(e)}")
    raise ValueError(f"No valid study found within 5 days prior to {end_date}")

def load_pastStudy_params(end_date, storage, study_name, direction='minimize'):
    """
    加载过去study的参数

    参数:
    - study_name: study名称，string
    - storage: 存储位置

    返回:
    - dict: 过去study的参数
    """
    try:
        past_study_name = find_correct_study_name(end_date, storage, study_name)
        past_study = optuna.load_study(study_name=past_study_name, storage=storage)
        best_trial_params = past_study.best_trial.params
        last_trial_params = past_study.trials[-1].params
        print(f"we found past study {past_study_name}, its best trial params are {best_trial_params}, going to use it to initialize the new study in {end_date}, direction is {direction}. Good luck!")
        study = optuna.create_study(study_name=study_name, storage=storage, load_if_exists=True, direction=direction)
        study.enqueue_trial(best_trial_params)
        study.enqueue_trial(last_trial_params)
    except ValueError as e:
        print(f"Error: {str(e)}")
        print(f"Creating a new study {study_name}, direction is {direction}.")
        study = optuna.create_study(study_name=study_name, storage=storage, load_if_exists=True, direction=direction)
    return study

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
    #input_df.to_csv('input_merge_df_tendays.csv', index=False)    
    return input_df