'''
 # @ Author: Lyuhong
 # @ Create Time: 2024-04-17 14:59:33
 # @ Modified by: Lyuhong
 # @ Modified time: 2024-04-17 14:59:52
 # @ Description: # -*- coding: utf-8 -*-
 '''
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1" 
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["VECLIB_MAXIMUM_THREADS"] = "1" 
os.environ["NUMEXPR_NUM_THREADS"] = "1" 
import pandas as pd
import calculation_24_jq as jieqi
from lmd_model.helper import FeatureMaker
import numpy as np
from datetime import datetime, timedelta
import time
from statsmodels.regression.linear_model import WLS, GLS
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.genmod.families import Gaussian
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
import datetime 

def add_mean_and_std_value(data_old, columns=['负荷预测', '联络线', '新能源', '竞价空间', 'crew_capacity']):
    """
    注意：columns必须选择info_date当天能够拿到的数据，如果是事后数据（例如价格），请选择add_lag_power_data函数
    
    目的：在模型里每一行的数据缺乏更大维度上的信息，这些信息往往是有价值的。例如当我们预测价格时如果能获得当天功率信息的均值，那么模型就能更好的判断这一行功率信息的价值和百分位。本函数计算指定列的日期分组平均值，并将这些平均值作为新列添加到原始 DataFrame 中。
    参数:
        data_old (pd.DataFrame): 包含必需数据的原始 DataFrame。必须包含 'info_date' 列，且该列类型为 datetime。
        columns (list): 需要计算平均值的列的列表，默认包含 '负荷预测', '联络线', '新能源', '竞价空间', 'crew_capacity'。
    行为:
        函数首先验证输入的 DataFrame 是否为 pandas DataFrame，且包含所有指定的列和一个 datetime 类型的 'info_date' 列。
        对于指定的每个列，如果其数据类型为对象（通常是字符串），尝试将其转换为 float 类型。
        然后，按 'info_date' 列分组计算指定列的均值，并将这些均值作为新列添加到原始 DataFrame 中。新列的名称为 'mean_' 后跟原列名称。
    异常:
        ValueError: 如果输入不是 DataFrame，或者缺少任何指定列，或者 'info_date' 列不是 datetime 类型，或者无法将列数据转换为 float。
        KeyError: 如果在计算均值后，指定的某个列在结果中不存在，无法将均值映射回原始数据。
    返回:
        pd.DataFrame: 增强后的 DataFrame，包含原始数据以及新增的均值列。
    示例:
        >>> import pandas as pd
        >>> data = pd.DataFrame({
        ...     'info_date': pd.to_datetime(['2021-01-01', '2021-01-01', '2021-01-02']),
        ...     '价格': [100, 200, 150],
        ...     '负荷预测': [300, 300, 450]
        ... })
        >>> enriched_data = add_meanValue(data)
        >>> print(enriched_data)
    """
    # 数据验证
    if not isinstance(data_old, pd.DataFrame):
        raise ValueError("data_old must be a pandas DataFrame.")
    
    data_old['info_date'] = pd.to_datetime(data_old['info_date'])
    # 列存在性验证
    missing_columns = [col for col in columns if col not in data_old.columns]
    if missing_columns:
        raise ValueError(f"Columns {missing_columns} not found in data_old.")
    # 日期类型检查
    if not pd.api.types.is_datetime64_any_dtype(data_old['info_date']):
        raise ValueError("`info_date` column must be of datetime type.")
    # 按 info_date 分组，并计算每个组的均值
    data = data_old.copy()
    
    for column in columns:
        if data[column].dtype == object:
            # Attempt to convert string to float
            try:
                data[column] = data[column].astype(float)
            except ValueError:
                raise ValueError(f"Column '{column}' contains non-numeric values that cannot be converted to float.")

    mean_values = data.groupby('info_date')[columns].mean().reset_index()
    std_values = data.groupby('info_date')[columns].std().reset_index()
    # 将来可以添加除了info_date更多的信息，例如同（info_date，d_n）的均值等
    # groupby的性能也需要观察，在大规模数据集上可能会有性能问题  
    # 计算的均值将被添加到原始 DataFrame 中，我们需要为每个均值创建一个新列
    for column in columns:
        # 创建均值列的名称
        mean_column_name = f'mean_{column}'
        std_column_name = f'std_{column}'
        # 计算均值，并将其合并回 df
        # 这里使用的方法是 map，它会将 info_date 的每个值映射到对应的均值上
        if column in mean_values.columns:  # Additional check to ensure column is in mean_values
            data[mean_column_name] = data['info_date'].map(mean_values.set_index('info_date')[column])
            data[std_column_name] = data['info_date'].map(std_values.set_index('info_date')[column])
        else:
            print(f"Warning: Column '{column}' not found in mean_values after groupby and mean calculation.")
            raise KeyError(f"Column '{column}' not found in mean_values. Cannot map mean values to data.")

    return data

def add_time_cube_features(df,time_points_per_day=24):
    '''
    功能：增强 pandas DataFrame，通过添加基于时间的和天文特征。目前包括小时的正弦和余弦变换、一年中天数的正弦和余弦变换，
    以及使用独热编码的24节气。在未来的更新中，可以加入更多的天文特征，如太阳和月球的轨道位置，工作日与周末，假日，日出和日落时间（需要考虑省份的地理特点），太阳高度角和方位角等。
    
    目的：给数据添加天文数据和时间特征，未来可以添加更多的天文特征，例如太阳月球运行轨道等。

    参数:
    df (pandas.DataFrame): 输入的 DataFrame，至少包含 'forecast_date', 'd_n', 和 'time_24' 列。

    返回:
    pandas.DataFrame: 添加了特征的 DataFrame，按 'forecast_date', 'd_n', 和 'hour' 排序，
                      删除了不必要的列，并且重置了索引。

    注意:
    - 假设存在一个名为 `jieqi` 的模块用于节气编码，以及一个名为 `FeatureMaker` 的类用于特征立方变换。
    - 'time_24' 应该是可以转换为 datetime 的格式。    
    '''
    print(f"Now is {datetime.datetime.now()}, start to add time and cube features")
    train_df = df.copy()
    df_sorted = train_df.sort_values(by=['forecast_date','d_n'])
    # 重置索引，丢弃旧的索引
    train_df = df_sorted.reset_index(drop=True)
    # 删除所有值均为NaN的列
    train_df = train_df.dropna(axis=1, how='all')
    # 添加24节气one hot 变量
    # 节气数据是按照index进行添加，因此在添加之前需要重置索引
    train_df = jieqi.jieqi_one_hot(train_df)
            
    def convert_time_to_cossin(df):
        # 确保 'info_date' 列是日期时间类型
        df['info_date'] = pd.to_datetime(df['info_date'], errors='coerce')
        
        # 计算正弦和余弦值
        df['sin_hour'] = np.sin(2 * np.pi * df['hour'] / time_points_per_day)
        df['cos_hour'] = np.cos(2 * np.pi * df['hour'] / time_points_per_day)
        df['sin_day_of_year'] = np.sin(2 * np.pi * df['info_date'].dt.day_of_year / 365)
        df['cos_day_of_year'] = np.cos(2 * np.pi * df['info_date'].dt.day_of_year / 365)
        return df
    
    train_df['hour'] = pd.to_datetime(train_df['time_24']).dt.hour
    train_df = convert_time_to_cossin(train_df)
    train_df = FeatureMaker.feature_cube(train_df)
    train_df = train_df.drop(columns=['time_24'])
    train_df = train_df.sort_values(['forecast_date', 'd_n', 'hour'])
    return train_df

def add_lag_daily_data(df,columns,lags,time_points_per_day):
    '''
    这个函数专门处理一天只有一个值的lag特征工程。

    Parameters:
        df (pd.DataFrame): 原始数据框。
        columns (list): 需要添加滞后特征的列名列表。
        lags (int): 滞后的天数列表。
        time_points_per_day (int): 每天的时间点数，应为24或96。

    Returns:
        pd.DataFrame: 添加了滞后特征的数据框。

    Raises:
        ValueError: 如果 time_points_per_day 的值不是预期的24或96。
    '''
    start_time = time.time()
    data = df.copy()
    if time_points_per_day == 96:
        start = 1
    elif time_points_per_day == 24:
        start = 0
    else:
        raise ValueError("time_points_per_day should be 24 or 96")
    # 预先计算每个滞后的索引偏移量
    lag_offsets = {lag: lag * time_points_per_day for lag in range(1,lags+1)}
    # 遍历每列和每个滞后值，添加滞后列
    for column in columns:
        for lag, offset in lag_offsets.items():
            # 生成滞后特征列的名称
            lag_col_name = f'{column}_oneday_lag{lag}'
            # 初始填充为 NaN
            data[lag_col_name] = pd.NA
            
            # 应用滞后，仅当 'hour' 为特定的起始时刻
            for i in range(offset, len(data)-time_points_per_day+1, time_points_per_day):
                if data.loc[i, 'hour'] == start:
                    data.loc[i:i + time_points_per_day - 1, lag_col_name] = data.loc[i - offset, column]
    execution_time = time.time() - start_time  # 计算总执行时间
    print(f"Execution time for add_lag_daily_data: {execution_time} seconds")
    return data

def add_lag_power_data(df, mean_lag, std_lag, time_points_per_day=24, is_actual_data=True):
    """
    此函数用于给Y数据添加基于时间滞后的特征。主要功能包括：添加前time_points_per_day小时的Y数据、计算特定时间滞后的y均值和标准差。
    函数首先复制输入的 DataFrame，按照 'forecast_date', 'd_n', 'hour' 排序后拆分成numpy格式数据。如果数据不符合这样的格式，建议对数据进行改造，forecast_date=info_date-n_predate, d_n=n_predate.
    对每一个 'forecast_date'，该函数将查找前一天同一时间的y数据，并将这些数据作为新特征添加到 DataFrame 中。
    如果提供了 `mean_lag` 和 `std_lag` 参数，则函数还将计算从当前预测日往前推指定天数的电量均值和标准差，并添加到 DataFrame 中。

    参数:
    - df (pandas.DataFrame): 需要处理的 DataFrame，必须包含 'info_date', 'forecast_date', 'hour', 'y' 等列。
    - mean_lag (int or False): 指定计算均值的时间滞后天数。如果为 False，则不计算均值。
    - std_lag (int or False): 指定计算标准差的时间滞后天数。如果为 False，则不计算标准差。
    - is_actual_data (bool, optional): 指定输入数据是否为实际或者日前数据。默认为 True，表示输入数据为实际数据，需要进行滞后处理。

    返回:
    - pandas.DataFrame: 处理后的 DataFrame，其中包含新增的滞后电量数据列、均值和标准差列，索引重置后的结果。

    注意:
    - 执行此函数可能需要较长时间，取决于输入 DataFrame 的大小和计算的复杂度。
    - 确保输入的 DataFrame 中包含必要的列，且时间列的数据格式正确。
    - 本函数目前（20240418）只支持实际数据，未来需要支持日前数据，并推广到所有的非预测数据。
    """
    import datetime 
    print(f"Now is {datetime.datetime.now()}, start to add lag power data features")
    start_time = time.time()
    new_df = df.copy()
    new_df['info_date'] = pd.to_datetime(new_df['info_date'])
    new_df['forecast_date'] = pd.to_datetime(new_df['forecast_date'])
    new_df.sort_values(['forecast_date', 'd_n', 'hour'], inplace=True)
    len_df = len(new_df)
    
    previous_y_cols = {f'prev_y_{i + 1}': np.full(len_df, np.nan) for i in range(time_points_per_day)}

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
    
    #print(f"unique_forecastDate_np is {unique_forecastDate_np}")
    #print(f"data_dict['info_date'] are {data_dict['info_date']}")
    
    for foreDate in unique_forecastDate_np:
        # 假设forecast_date=0101，info_date=0102-0111，那么y的滞后1天的添加是0101-1天即1231的y值.所以我们先查找到info_date=1231的y值，然后将这个y值添加到所有forecast_date=0101的行中
        if is_actual_data == True:
            previous_date = foreDate - np.timedelta64(1, 'D')
        else:
            previous_date = foreDate
        mask = (data_dict['info_date'] == previous_date)
        # Check if any data exists for the previous day
        if np.any(mask):
            hours = data_dict['hour'][mask] # info_date==1231的所有小时
            unique_hours, indices = np.unique(hours, return_index=True) # info_date=1231的所有小时对应的index
            # Check if there is a complete set of hours (0-23) for the previous day
            if time_points_per_day == 96:
                # 1-96
                start_point = 1
                end_point = 97
            else:
                # 0-23
                start_point = 0
                end_point = time_points_per_day
            if np.array_equal(unique_hours, np.arange(start_point,end_point)):
                #print(f"Found complete set of hours for {previous_date}.")
                sorted_indices = np.sort(indices)[:time_points_per_day]  # Take the first set if there's more than one
                for j, hour_idx in enumerate(sorted_indices):
                    y_val = data_dict['y'][mask][hour_idx] #info_date=1231的每个小时对应的y的值
                    date_indices = np.where(data_dict['forecast_date'] == foreDate)[0] #对应forecast_date=0101的所有的index
                    for date_index in date_indices:
                        previous_y_cols[f'prev_y_{j + 1}'][date_index] = y_val
        else:
            print(f"No data found for {previous_date}.")
    # for col, values in previous_y_cols.items():
    #      new_df[col] = values
    new_cols_df = pd.DataFrame(previous_y_cols)
    new_df = pd.concat([new_df, new_cols_df], axis=1)
    # if判断耗时比遍历耗时更多，因此我们通过遍历两次来减少if判断的次数。
    if mean_lag is not False:
        # 给所有forecast_date=0101的行，添加info_date=[1231-mean_lag:1231]的y的均值
        date_to_mean_value = {}
        for cur_date in unique_forecastDate:
            lag_date = cur_date - pd.Timedelta(days=mean_lag)
            if is_actual_data == True:
            # 注意不包含cur_date，即当前forecast_date=0101的y的实际数据，因为当天你取不到
                valid_data = new_df[(new_df['info_date'] >= lag_date) & (new_df['info_date'] < cur_date)]
            else:
                valid_data = new_df[(new_df['info_date'] >= lag_date) & (new_df['info_date'] <= cur_date)]
            # Compute the mean for the selected data
            date_to_mean_value[cur_date] = valid_data['y'].mean() if not valid_data.empty else np.nan
        
        # Map the computed means to each row in the DataFrame based on its info_date
        #new_df['lagged_mean_y'] = new_df['forecast_date'].map(date_to_mean_value)
        mean_y_series = new_df['forecast_date'].map(date_to_mean_value)
        new_df = pd.concat([new_df, mean_y_series.rename('lagged_mean_y')], axis=1)
    if std_lag is not False:
        date_to_std_value = {}
        for cur_date in unique_forecastDate:
            lag_date = cur_date - pd.Timedelta(days=std_lag)
            if is_actual_data == True:
            # 注意不包含cur_date，即当前forecast_date=0101的y的实际数据，因为当天你取不到
                valid_data = new_df[(new_df['info_date'] >= lag_date) & (new_df['info_date'] < cur_date)]
            else:
                valid_data = new_df[(new_df['info_date'] >= lag_date) & (new_df['info_date'] <= cur_date)]
            # Compute the mean for the selected data
            date_to_std_value[cur_date] = valid_data['y'].std() if not valid_data.empty else np.nan
        
        # Map the computed means to each row in the DataFrame based on its info_date
        #new_df['lagged_std_y'] = new_df['forecast_date'].map(date_to_std_value)
        std_y_series = new_df['forecast_date'].map(date_to_std_value)
        new_df = pd.concat([new_df, std_y_series.rename('lagged_std_y')], axis=1)
    # Update the DataFrame with the new columns
    end_time = time.time()
    print(f"Execution time for add_lag_power_data: {end_time - start_time} seconds")
    return new_df.reset_index(drop=True)

def add_specific_Lag_features(df, max_hour_lag, max_dn_lag, max_forecast_day_lag, hour_gap=1, dn_gap=24, day_gap=240):
    """
    为指定的DataFrame添加具体的滞后特征。此函数特别针对风速等变量，按照设定的小时滞后、d_n滞后和预测日滞后进行特征生成。
    通过对特定列进行时间偏移，此函数能够帮助构建模型时考虑到时间序列的前期数据影响。如果一天的时间点为96，那么你需要相应修改hour_gap，dn_gap和day_gap参数。

    参数:
    - df (pandas.DataFrame): 需要处理的 DataFrame，必须包含 'forecast_date', 'd_n', 'hour' 以及 'info_date' 等列。
    - max_hour_lag (int): 指定小时滞后的最大延迟，以小时为单位。
    - max_dn_lag (int): 指定 d_n 滞后的最大延迟，通常 d_n 代表日间序号，以天内的小时数为单位。
    - max_forecast_day_lag (int): 指定预测日滞后的最大延迟，以天为单位。
    - hour_gap (int, optional): 用于计算小时滞后的间隔，默认为 1 小时。
    - dn_gap (int, optional): 用于计算 d_n 滞后的间隔，默认为 24 小时，即一整天。
    - day_gap (int, optional): 用于计算预测日滞后的间隔，默认为 240 小时，即十天。

    返回:
    - pandas.DataFrame: 添加了滞后特征的 DataFrame，其中新添加的列命名规则为 `原始列名_lag_滞后时长单位`。

    注意:
    - 函数会根据 'forecast_date', 'd_n', 'hour' 进行排序，确保数据按照时间顺序排列。
    - 确保输入的 DataFrame 中包含必要的时间列，并且时间列的数据格式正确。
    - 调整 hour_gap, dn_gap, day_gap 参数以适应不同的分析需求和数据周期性。
    """
    print(f"Now is {datetime.datetime.now()}, start to add specific lag features")
    # 确保DataFrame是按期望的顺序排序
    new_df = df.copy()
    new_df = new_df.sort_values(['forecast_date', 'd_n', 'hour'])
    new_df['info_date'] = pd.to_datetime(new_df['info_date'])
    new_df = new_df.reset_index(drop=True)
    print(f"hour gap is {hour_gap}, dn gap is {dn_gap}, day gap is {day_gap}, if they are not meet your expectation, please change them")
    # 对每个需要滞后的列进行处理
    # 理论上应该是双重list，外部list是每一个可以（而不是需要）加lag的变量名，内部list是每一个变量名对应的max_hour_lag，max_dn_lag，max_forecast_day_lag 滞后时间（int or False），但是目前没有采用这个方案。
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

    new_df = new_df.sort_values(['forecast_date', 'd_n', 'hour'])
    return new_df.reset_index(drop=True)

def add_specific_rollingLag_features(df,max_hour_lag,max_dn_lag,max_forecast_day_lag,columns=None,hour_gap=1,dn_gap=24, day_gap=240):
    """
    介绍：
    add_specific_Lag_features 和 add_specific_rollingLag_features 在基本结构上非常相似，都旨在为 DataFrame 添加滞后特征。主要区别在于它们各自处理的数据列类型和预设的处理目标。如果一天的时间点为96，那么你需要相应修改hour_gap，dn_gap和day_gap参数。
    
    两个函数的关键区别：
    add_specific_Lag_features:
    这个函数主要针对包含 "风速" 字样的列，但不包括 "rolling" 或 "lag" 字样的列。
    它的目的是为特定的风速测量数据添加时间滞后特征，这通常用于分析风速的时间序列数据，例如在天气预测或环境研究中。
    add_specific_rollingLag_features:

    这个函数专门处理包含 "rolling" 字样的列。
    "rolling" 通常指的是已经应用了滚动窗口计算的数据，例如移动平均或移动标准差等。此函数的目标是为这些已经进行过一定预处理的数据列添加滞后特征。
    
    应用：
    根据你的数据特点和分析需求选择合适的函数。如果你正在处理原始的风速数据，那么使用 add_specific_Lag_features 可能更加适合；而如果数据已经过滚动窗口等统计处理，那么 add_specific_rollingLag_features 可能更符合需求。
    """
    print(f"Now is {datetime.datetime.now()}, start to add specific rolling lag features")
    # 确保DataFrame是按期望的顺序排序
    new_df = df.copy()
    new_df = new_df.sort_values(['forecast_date', 'd_n', 'hour'])
    new_df = new_df.reset_index(drop=True)
    print(f"hour gap is {hour_gap}, dn gap is {dn_gap}, day gap is {day_gap}, if they are not meet your expectation, please change them")
    # 对每个需要滞后的列
    if columns is None:
        print("we did not specify the columns, so we will use all columns that contain 'rolling' in the name")
        columns = [col for col in new_df.columns if 'rolling' in col]
    for col in columns:
        # 处理每个小时的滞后
        if max_hour_lag is not False:
            for lag in range(1, max_hour_lag + 1):
                new_df[f'{col}_lag_{lag}h'] = new_df[col].shift(lag * hour_gap)
        # 处理每个d_n的滞后
        if max_dn_lag is not False:
            for lag in range(1, max_dn_lag + 1):
                new_df[f'{col}_lag_{lag}dn'] = new_df[col].shift(lag * dn_gap)  # 24代表d_n的周期
        # 处理每个预测日的滞后
        if max_forecast_day_lag is not False:
            for lag in range(1, max_forecast_day_lag + 1):
                new_df[f'{col}_lag_{lag}fd'] = new_df[col].shift(lag * day_gap)  # 240代表forecast_date的周期

    return new_df.reset_index(drop=True)

def verify_data_continuity_and_clean(old_df,how_much_dn=10,how_much_hour=24):
    '''
    目的：时间序列特征工程为了确保计算高效性，一般是基于index对数据进行处理。因此验证数据index的连续性和完整性变得非常重要。本函数检验数据在d_n和小时维度上（不包含日级别）是否连续，并清理不连续的数据。
    
    参数：
        old_df (DataFrame): 原始的DataFrame，需要包含 'forecast_date', 'd_n', 'hour' 字段。
        
    过程：
        1. 将 'forecast_date' 字段转换为 datetime 类型，确保日期格式的一致性。
        2. 按 'forecast_date', 'd_n', 'hour' 排序并重置索引，确保数据的顺序性。
        3. 检查每个 'forecast_date' 和 'd_n' 下 'hour' 的连续性。任何非24小时连续的日期将被记录并在数据集中剔除。
        4. 检查 'forecast_date' 下 'd_n' 的连续性。默认情况下，'d_n' 应连续出现从1到10的值。特别地，对数据集中最后九天的处理逻辑会有所不同，根据距离数据集最后日期的间隔调整 'd_n' 的期望范围。
        
    返回：
        DataFrame: 经过清理的DataFrame，如果发现连续性问题，相应的数据将被移除。

    注意：
        本函数假设 'forecast_date' 字段存在于输入的DataFrame中，并且所有输入的日期和时间格式是正确的或已经被适当处理过。
        
    '''
    print(f"Now is {datetime.datetime.now()}, start to verify data continuity and clean")
    df = old_df.copy()
    # 转换forecast_date为datetime类型以防万一
    df['forecast_date'] = pd.to_datetime(df['forecast_date'])
    # 确保数据按日期排序
    df = df.sort_values(by=['forecast_date', 'd_n', 'hour']).reset_index(drop=True)  
    # 初始化检查
    error_dates_hours = set()  # 存储时段不连续的日期
    error_dates_dn = set()  # 存储d_n不连续的日期
    # 确定数据集中最后一个forecast_date
    last_date = df['forecast_date'].max()
    # 如果你的数据不是d-n 1-10的话需要做调整
    last_9_days = [last_date - pd.Timedelta(days=i) for i in range(how_much_dn-1)]  # 最后9天的日期列表
    anomalies_last_days = {}  # 存储最后9天d_n值异常的日期
    
    # 第一阶段：检查小时和d_n的连续性
    for (forecast_date, d_n), group in df.groupby(['forecast_date', 'd_n']):
        hours = group['hour'].tolist()
        if hours != list(range(how_much_hour)):  # 检查是否连续
            error_dates_hours.add(forecast_date)
    # 删除hour不连续的数据
    if error_dates_hours:
        df = df[~df['forecast_date'].isin(error_dates_hours)]
    # 第二阶段：检查每个forecast_date的d_n连续性
    for forecast_date, group in df.groupby('forecast_date'):
        dns = group['d_n'].unique().tolist()
        expected_dns = list(range(1, how_much_dn+1))  # 默认情况下，期望的d_n范围是1到10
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
        print(f"D_n anomalies in the last {how_much_dn-1} days: {anomalies_last_days}")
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
    
def calculate_rolling_statistics(old_df, rolling_days, method, cycle, dn_num=10,hour_num=24):
    """
    计算并添加滚动统计数据至DataFrame中。此函数可应用于时间序列数据，如风速，以计算滚动平均值和标准差。本函数假定原数据里包含'hour'列，其格式为int，如果时间点是24小时制，'hour'列应包含0到23的整数。
    
    参数:
        old_df (pd.DataFrame): 包含原始时间序列数据的DataFrame。应该包括'forecast_date'，'d_n'，'hour'，以及至少一个数据列。
        rolling_days (list): 滚动统计的天数，以长度为3的列表形式的int数据给出，例如[3, 7, 14]代表计算3天、7天和14天的滚动统计数据。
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
    day_num = dn_num * hour_num
    print(f"the data set has {day_num} data points per day")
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
    # dn级别的滚动统计数据添加
    if method['mean'][0] is True or method['std'][0] is True:
        for index_i in range(num_rows):
            #当hour=0时，我们知道接下来24个数据点都是关于同一个dn的数据，因此我们可以将获得的特征工程数据直接应用到这24个数据点上，避免了反复的数据检测和定位。
            if data_dict['hour'][index_i] == 0:
                # Initialize lists to hold segments for calculations
                h_city_weighted_segments = []
                h_province_segments = []      
                # 根据cycle（1，7，28天）和rolling_days的值，计算滚动统计数据
                for point in range(cycle * rolling_days[0], -1, -1):
                    index = index_i - (point * day_num) # 240是一个forecast_date的数据，即10个dn，每个dn有24个小时，未来应该超参数化
                    A = max(index, 0)
                    B = min(A + hour_num, num_rows) # 24应该超参数化
                    # 数据左开右闭，即不包含B
                    h_city_weighted_segments.extend(data_dict['风速_平均_100米_城市加权'][A:B])
                    h_province_segments.extend(data_dict['风速_平均_100米_省内'][A:B])
                # Calculate mean and std dev from the accumulated segments
                mean_city = np.mean(h_city_weighted_segments)
                std_city = np.std(h_city_weighted_segments)
                mean_prov = np.mean(h_province_segments)
                std_prov = np.std(h_province_segments)
                # 如果一天数据点是96，那么需要做修改
                for i in range(hour_num):
                    if index_i + i < num_rows:  # Ensure index is within bounds
                        h_mean_city_weighted[index_i + i] = mean_city
                        h_std_city_weighted[index_i + i] = std_city
                        h_mean_province[index_i + i] = mean_prov
                        h_std_province[index_i + i] = std_prov
    # 天级别的滚动统计
    if method['mean'][1] is True or method['std'][1] is True:    
        for index_i in range(num_rows):                
            if data_dict['d_n'][index_i] == 1:
                dn_city_weighted_segments = []
                dn_province_segments = []
                # cycle:7, rolling_days[1]:3,
                # index_i:10000,
                # point = range(21, -1, -1) = [21, 20, 19, ..., 1, 0]
                # point:20, index:10000-20*240=5200, A:5200, B:5200+24=5224
                # point:3, index:10000-3*240=9280, A:9280, B:9280+24=9304
                for point in range(cycle * rolling_days[1], -1, -1):
                    index = index_i - (point * day_num) #未来应该超参数化 
                    A = max(index, 0)
                    B = min(A + 24, num_rows) # 未来应该超参数化
                    # Append data segments to lists
                    dn_city_weighted_segments.extend(data_dict['风速_平均_100米_城市加权'][A:B])
                    dn_province_segments.extend(data_dict['风速_平均_100米_省内'][A:B])
                # Calculate mean and std dev from the accumulated segments
                mean_city = np.mean(dn_city_weighted_segments)
                std_city = np.std(dn_city_weighted_segments)
                mean_prov = np.mean(dn_province_segments)
                std_prov = np.std(dn_province_segments)
                for i in range(day_num):
                    if index_i + i < num_rows:  # Ensure index is within bounds
                        dn_mean_city_weighted[index_i + i] = mean_city
                        dn_std_city_weighted[index_i + i] = std_city
                        dn_mean_province[index_i + i] = mean_prov
                        dn_std_province[index_i + i] = std_prov
    # hour级别的滚动统计        
    if  method['mean'][2] is True or method['std'][2] is True: 
        for index_i in range(num_rows):           
            fdh_city_weighted_segments = []
            fdh_province_segments = []
            for point in range(cycle * rolling_days[2], -1, -1):
                index = index_i - (point * day_num) #未来应该超参数化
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
    print(f"Execution time for calculate_rolling_statistics: {end_time - start_time} seconds")
    return df

def add_features_from_bestParams(df, best_params):
    print(f"Now is {datetime.datetime.now()}, start to add features from best_params")
    train_df_in_function = df.copy()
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
    # 天级别添加滚动统计指标    
    train_df_in_function = calculate_rolling_statistics(old_df=train_df_in_function, rolling_days=one_rolling_days, method=one_method, cycle=1)
    # 周期为7天的滚动统计指标
    train_df_in_function = calculate_rolling_statistics(old_df=train_df_in_function, rolling_days=seven_rolling_days, method=seven_method, cycle=7)
    # 周期为28天的滚动统计指标
    train_df_in_function = calculate_rolling_statistics(old_df=train_df_in_function, rolling_days=twentyeight_rolling_days, method=twentyeight_method, cycle=28)
    # 检测数据集在时间上的连续性，并清理数据集，因为我们之后会用到的时间滞后特征是以数据集的index为轴进行计算的，所以这一步很重要
    # train_df_in_function = verify_data_continuity_and_clean(old_df=train_df_in_function)，为节约时间，已将这段代码上移到tuning函数
    # 以forecast_date，d_n, hour为索引，添加额外的特征
    train_df_in_function = add_specific_rollingLag_features(df=train_df_in_function, max_hour_lag=max_rollingHour_lag, max_dn_lag=max_rollingDn_lag, max_forecast_day_lag=max_rollingForecastday_lag)
    train_df_in_function = add_specific_Lag_features(df=train_df_in_function, max_hour_lag=max_Hour_lag, max_dn_lag=max_Dn_lag, max_forecast_day_lag=max_Forecastday_lag)
    train_df_in_function = add_lag_power_data(train_df_in_function, mean_lag=power_mean_lag, std_lag=power_std_lag)
    #剔除掉train_df里全列都为缺失值的列
    train_df_in_function = train_df_in_function.dropna(axis=1, how='all')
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

#回归模型的系数添加，对于有线性关系的预测模型有用。例如竞价空间与价格之间。需要考虑延后多少天，例如使用过去30天的数据进行回归，将系数和截距添加到未来第三天的数据上。
def rolling_prediction(how_much_days, df, X_col, y_col, n_predate=2, day_points=96):
    """
    回归模型的系数添加，对于有线性关系的预测模型有用。例如竞价空间与价格之间。需要考虑延后多少天，例如使用过去30天的数据进行回归，将系数和截距添加到未来第三天的数据上。

    此函数对指定数据框中的数据应用三种回归模型：线性回归、加权最小二乘法和广义线性模型。基于过去的数据来预测未来的值，并将回归模型的系数和截距更新到原数据框中。

    参数：
    - how_much_days (int): 每个滚动窗口包含的天数。
    - df (pd.DataFrame): 包含数据的数据框。
    - X_col (str): 作为自变量的列名。
    - y_col (str): 作为因变量的列名。
    - n_predate (int, 可选): 预测未来的天数，默认为2天。
    - day_points (int, 可选): 每天的数据点数，默认为96。

    返回：
    - pd.DataFrame: 更新后的数据框，包含每个模型的系数和截距。

    运行逻辑：
    1. 首先复制输入的数据框，避免修改原始数据。
    2. 初始化存储回归系数和截距的列。
    3. 按日期排序数据框，确保数据的时间顺序性。
    4. 遍历数据框中的每一个独立日期，根据指定的窗口长度选择数据。
    5. 对所选窗口数据应用三种回归模型，分别计算并存储每种模型的系数和截距。
    6. 将系数和截距更新到对应未来日期的记录中。

    示例：
    --------
    >>> price_df['info_date'] = pd.to_datetime(price_df['info_date'])
    >>> price_df = rolling_prediction(how_much_days=10, df=price_df, X_col='竞价空间', y_col='价格', n_predate=2, day_points=96)
    >>> price_df_df.head()

    注意：
    - 确保 'info_date' 列已转换为 datetime 类型以正确处理日期运算。
    - 函数内部不处理缺失值，需要在传入数据前进行清洗和处理。
    """
    df = df.copy()
    # Initialize columns for storing coefficients and intercepts
    window_length = how_much_days * day_points
    lr_Intercept = f"lr_Intercept_{how_much_days}days"
    lr_Coefficient = f"lr_Coefficient_{how_much_days}days"
    wls_Intercept = f"wls_Intercept_{how_much_days}days"
    wls_Coefficient = f"wls_Coefficient_{how_much_days}days"
    glm_Intercept = f"glm_Intercept_{how_much_days}days"
    glm_Coefficient = f"glm_Coefficient_{how_much_days}days"
    df[lr_Intercept] = np.nan
    df[lr_Coefficient] = np.nan
    df[wls_Intercept] = np.nan
    df[wls_Coefficient] = np.nan
    df[glm_Intercept] = np.nan
    df[glm_Coefficient] = np.nan
    df[X_col] = df[X_col].astype(float)  # 确保价格列是浮点数类型
    df[y_col] = df[y_col].astype(float)  # 确保价格列是浮点数类型
    # Sort DataFrame by info_date if it's not already sorted
    df.sort_values(['info_date', 'hour'], inplace=True)
    # Calculate date ranges for training and prediction
    unique_dates = sorted(df['info_date'].unique())
    for i in range(len(unique_dates) - (how_much_days + n_predate -1)):
        start_date = unique_dates[i]
        end_date = unique_dates[i + how_much_days - 1]
        target_date = unique_dates[i + how_much_days + n_predate - 1]
        try:
        # Select window of data for model training
            mask = (df['info_date'] >= start_date) & (df['info_date'] <= end_date)
            X_window = df.loc[mask, X_col].values.reshape(-1, 1)
            y_window = df.loc[mask, y_col].values
            
            # Check for NaNs and handle them
            if np.any(np.isnan(y_window)):
                print(f"NaNs detected in y_window for date range {start_date} to {end_date}")
                # Option 1: Remove rows with NaNs
                valid_idx = ~np.isnan(y_window)
                X_window = X_window[valid_idx]
                y_window = y_window[valid_idx]

                if len(y_window) < how_much_days/2:  # Skip if no valid data points
                    print(f"Skipping date range {start_date} to {end_date} due to lack of valid data points")
                    continue

            # Fit Linear Regression model
            lr = LinearRegression().fit(X_window, y_window)

            # Fit Weighted Least Squares (WLS)
            weights = 1.0 / (X_window ** 2)
            wls = WLS(y_window, sm.add_constant(X_window), weights=weights).fit()

            # Fit Generalized Linear Model (GLM)
            glm = GLM(y_window, sm.add_constant(X_window), family=Gaussian()).fit()
        except Exception as e:
            print(f"Error occurred for date range {start_date} to {end_date}: {e}")
        else:
            # If no exception, print the model parameters
            #print(f"Date range {start_date} to {end_date} processed successfully")
            #print(f"Linear Regression coefficients: {lr.coef_}, intercept: {lr.intercept_}")
            #print(f"WLS coefficients: {wls.params}, intercept: {wls.params[0]}")
            #print(f"GLM coefficients: {glm.params}, intercept: {glm.params[0]}")
            # Store coefficients and intercepts in the DataFrame
            df.loc[df['info_date'] == target_date, lr_Intercept] = lr.intercept_
            df.loc[df['info_date'] == target_date, lr_Coefficient] = lr.coef_[0]
            df.loc[df['info_date'] == target_date, wls_Intercept] = wls.params[0]
            df.loc[df['info_date'] == target_date, wls_Coefficient] = wls.params[1]
            df.loc[df['info_date'] == target_date, glm_Intercept] = glm.params[0]
            df.loc[df['info_date'] == target_date, glm_Coefficient] = glm.params[1]
        
    df.sort_values(['info_date', 'hour'], inplace=True)
    return df

# price_df = rolling_prediction(how_much_days=10, df=price_df, X_col='竞价空间', y_col='价格', n_predate=2, day_points=96)

def clean_dataframe(data):
    df = data.copy()
    original_columns = set(df.columns)
    cols_to_drop = [col for col in df.columns if (df[col].isna().all() or df[col].nunique() == 1)]
    # 防止节气特征被误删
    cols_to_drop = [col for col in cols_to_drop if 'info_date' not in col] 
    cols_to_drop = [col for col in cols_to_drop if 'forecast_date' not in col] 
    # 保存剔除前的列名
    original_cols = df.columns.tolist()
    # 剔除这些列
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
    # 保存剔除后的列名
    remaining_cols = df.columns.tolist()
    # 对比剔除前后的列名
    print("因为全列为nan或者单一值被剔除的列有：", list(set(original_cols) - set(remaining_cols)))
    # 剔除全列为缺失值的列
    df = df.dropna(axis=1, how='all')
    # 获取剔除后的列名
    remaining_columns = set(df.columns)
    # 确定被剔除的列名
    removed_columns = original_columns - remaining_columns
    # 打印被剔除的列名
    if len(removed_columns) > 0:
        print("在prepare_data结束阶段全列为缺失值被剔除的特征:", removed_columns)
    # 剔除整行为缺失值的行
    df = df.dropna(axis=0, how='all')
    # reset index
    df = df.reset_index(drop=True)
    return df