import logging
import pandas as pd

from pathlib import Path
from typing import Union
from tqdm import tqdm
from sklearn.base import BaseEstimator, TransformerMixin
from scipy import stats

from mbp.preprocessing.loader import Loader
from mbp.transformers.eye_gaze import EyeGazeFeatures, AversionExtractor
from mbp.transformers.head_pose import HeadPoseFeatures

from sit_kit.data.datasets import initialize_active_datasets
from sit_kit.data.loader import SITDatasetConfig, DatasetLoader
from sit_kit.data.types import SITVersion, SIT_PARTS, SITCondition

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%d-%b-%y %H:%M:%S',
    level=logging.NOTSET
)

eye_gaze_columns = ['gaze_angle_x', 'gaze_angle_y']
head_columns = ['pose_Rx', 'pose_Ry', 'pose_Rz']
au_intensity_columns = ['AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU06_r',
                        'AU07_r', 'AU09_r', 'AU10_r', 'AU12_r', 'AU14_r',
                        'AU15_r', 'AU17_r', 'AU20_r', 'AU23_r', 'AU25_r',
                        'AU26_r', 'AU45_r']
au_presense_columns = ['AU01_c', 'AU02_c', 'AU04_c', 'AU05_c',
                       'AU06_c', 'AU07_c', 'AU09_c', 'AU10_c',
                       'AU12_c', 'AU14_c', 'AU15_c', 'AU17_c',
                       'AU20_c', 'AU23_c', 'AU25_c', 'AU26_c',
                       'AU28_c', 'AU45_c']
general_info_columns = ['frame', 'timestamp', 'confidence', 'success']

def calculate_cumulative(dataframe: pd.DataFrame,
                         column: str) -> pd.DataFrame:
    cumulative_column = f'{column}s'
    dataframe[cumulative_column] = dataframe[column]
    clips = sorted(dataframe['clip'].unique())
    for index, clip in enumerate(clips[1:], 1):
        max_value = dataframe[dataframe['clip'] == clips[index - 1]][
            cumulative_column].max()
        dataframe.loc[
            dataframe['clip'] == clip, cumulative_column] += max_value
    return dataframe

def add_part_information(dataframe: pd.DataFrame, sit_version: SITVersion):
    def helper(condition, part, speaker):
        dataframe.loc[condition, 'part'] = part
        dataframe.loc[condition, 'speaker'] = speaker

    parts = SIT_PARTS[sit_version]
    for clip in parts:
        for part in parts[clip]:
            condition = (dataframe['clip'] == int(clip))

            if part.start is not None:  # todo check for online versions, as the condition is based on timestamps on not timestamp!
                condition &= (dataframe['timestamps'] >= part.start)
            if part.end is not None:
                condition &= (dataframe['timestamps'] < part.end)

            helper(condition, part.name, part.speaker)

    return dataframe

class OpenFaceFeaturePreparator:
    def __init__(self, dataset: SITDatasetConfig, output_filepath: Union[str, Path]):
        self._dataset = dataset
        self._output_filepath = output_filepath

        file_loader = Loader(self._dataset.processed / 'open_face_features', # todo define in __main__
                        ['*.csv'])
        dataset_loader = DatasetLoader(dataset)
        dataset_loader.files = file_loader.load()
        self._datafiles = dataset_loader.load()

    def _get_participant_features(self, participant_id):
        participant_features = []
        columns_to_include = [
            *general_info_columns,
            *eye_gaze_columns, *head_columns,
            *au_intensity_columns, *au_presense_columns,
        ]

        for index, file in self._datafiles[
            self._datafiles['id'] == participant_id].iterrows():
            file_features = pd.read_csv(file['path'])
            file_features = file_features[columns_to_include].copy()
            file_features['id'] = file['id']
            file_features['clip'] = file['clip']
            participant_features.append(file_features)
        participant_features = pd.concat(participant_features)
        participant_features = participant_features.reset_index(drop=True)

        return participant_features

    def run(self):
        frames = []
        ids = self._datafiles['id'].unique()
        for participant_id in tqdm(ids):
            p_features = self._get_participant_features(participant_id)
            p_features['successful'] = p_features.T.apply(
                lambda x: x['confidence'] >= 0.75 and x['success'])
            indices_to_exclude = p_features[
                p_features['successful'] != 1].index
            if len(indices_to_exclude) < len(p_features) / 10:
                p_features = p_features.drop(
                    indices_to_exclude).reset_index(drop=True)
                p_features.loc[p_features['timestamp'] == 0, 'timestamp'] = 0.001
                p_features = calculate_cumulative(p_features, 'frame')
                p_features = calculate_cumulative(p_features, 'timestamp')
                p_features = p_features.drop(columns=['successful', *general_info_columns])
                frames.append(p_features)
            else:
                logging.warning(f'Unsuccessfully extracted frame count exceeds the threshold. '
                                f'Excluding participant with {participant_id=}')

        frames = pd.concat(frames).reset_index(drop=True)
        frames = add_part_information(frames, self._dataset.sit_version)
        frames.to_csv(self._output_filepath, index=False)


class ActionUnitFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        item = {}
        for au in au_presense_columns:
            item.update({
                f'{au}_mean': X[au].mean(),
                f'{au}_onsets': ((X[au] == 1) & (X[au].shift(1) == 0)).sum()
            })
        for au in au_intensity_columns:
            item.update({
                f'{au}_mean': X[au].mean(),
                f'{au}_std': X[au].std(),
                f'{au}_median': X[au].median(),
            })

        return item


def get_transformer_functionals(transformer, data: pd.DataFrame, **params) -> dict:
    transformer = transformer(**params)
    features = transformer.fit_transform(data)
    return features

from collections import namedtuple
GeometrySetup = namedtuple('GeometrySetup', ['vfov', 'hfov'])
geometry = GeometrySetup(vfov=0.28880, hfov=0.50545)

def functionals_calculation_helper(item, data):
    item.update(
        get_transformer_functionals(
            transformer=ActionUnitFeatures,
            data=data
        )
    )

    item.update(
        get_transformer_functionals(
            transformer=EyeGazeFeatures,
            data=data[[*eye_gaze_columns, 'timestamps']])
    )

    item.update(
        get_transformer_functionals(
            transformer=HeadPoseFeatures,
            data=data[[*head_columns, 'timestamps', 'frames']])
    )

    # todo fix it in mbp lib
    temp = get_transformer_functionals(
        transformer=AversionExtractor,
        data=data[[*eye_gaze_columns, 'timestamps']],
        geometry=geometry)
    output = {
        'gaze_mean_view_distance_from_center': temp[
            'gaze_distance_from_center'].mean(),
        'gaze_std_view_distance_from_center': temp[
            'gaze_distance_from_center'].std(),
        'gaze_skew_view_distance_from_center': temp[
            'gaze_distance_from_center'].skew(),
        'gaze_kurtosis_view_distance_from_center': temp[
            'gaze_distance_from_center'].kurtosis(),
        'gaze_var_view_distance_from_center': temp[
            'gaze_distance_from_center'].var(),
        'gaze_min_view_distance_from_center': temp[
            'gaze_distance_from_center'].min(),
        'gaze_max_view_distance_from_center': temp[
            'gaze_distance_from_center'].max(),
        'gaze_mean_view_looks_at_display': temp[
            'gaze_looks_at_display'].mean(),
        'gaze_off_screen_fixations_sum': temp[
            'gaze_off_screen_fixations'].sum(),
    }
    item.update(
        output
    )

    return item


class OpenFaceFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, total: bool = False):
        self._total = total

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        indices = X['id'].unique() if self._total else X[
            ['id', 'part', 'speaker']].groupby(
            ['id', 'part', 'speaker']).mean().index

        new_data = []
        for index in indices:
            if self._total:
                item = {'id': index}
                condition = (X['id'] == index)
            else:
                p_id, part, speaker = index
                item = {'id': p_id, 'part': part, 'speaker': speaker}
                condition = (X['id'] == p_id) & (X['part'] == part) & (X['speaker'] == speaker)

            item = functionals_calculation_helper(item, X[condition])
            new_data.append(item)
        new_data = pd.DataFrame(new_data)

        return new_data


# class AudioVisualFeatureCombiner: # todo delete
#     def __init__(self, visual_features, audio_feature_files,
#                  labels, output_filepath):
#         self._visual_features = visual_features
#         self._audio_feature_files = audio_feature_files
#         self._labels = labels
#         self._output_filepath = output_filepath
#
#     def _get_audio_features(self):
#         print('Transforming audio features...')
#         all_features = pd.DataFrame()
#         for file in tqdm(self._audio_feature_files):
#             features = pd.read_csv(file)
#             pid_features = {'id': features['id'][0]} #[-6:]}  # todo
#             # features = features.drop(columns=['file', 'start', 'end', 'id'])
#             features = features.drop(columns=['id'])
#             for j, row in features.iterrows():
#                 part = row['part']
#                 columns = row.drop(['part']).index
#                 for column in columns:
#                     pid_features[f'audio_{column}_{part}'] = row[column]
#             all_features = pd.concat(
#                 [all_features, pd.DataFrame([pid_features])])
#         return all_features.reset_index(drop=True)
#
#     def _transform_visual_features(self):
#         print('Transforming visual features...')
#         ids = self._visual_features['id'].unique()
#         parts = self._visual_features['part'].unique()
#         speakers = self._visual_features['speaker'].unique()
#         columns = self._visual_features.drop(columns=['id', 'part', 'speaker']).columns
#         all_features = pd.DataFrame()
#         for pid in tqdm(ids):
#             pid_features = {'id': pid}
#             for part in parts:
#                 for speaker in speakers:
#                     for column in columns:
#                         condition = ((self._visual_features['id'] == pid) &
#                                      (self._visual_features['part'] == part) &
#                                      (self._visual_features['speaker'] == speaker))
#                         if column.startswith('AU'):
#                             pid_features[
#                                 f'facial_{column}_{part}_{speaker}'
#                             ] = self._visual_features[condition][column].mean()
#                         else:
#                             pid_features[
#                                 f'{column}_{part}_{speaker}'
#                             ] = self._visual_features[condition][column].mean()
#             all_features = pd.concat(
#                 [all_features, pd.DataFrame([pid_features])])
#         return all_features.reset_index(drop=True)
#
#     def run(self):
#         audio_features = self._get_audio_features()
#         visual_features = self._transform_visual_features()
#         # labels = self._labels[(self._labels[SITCondition.ASD] == 1) |
#         #                       (self._labels[str(SITCondition.HG)] == 1)]
#         features = pd.merge(self._labels[['id', SITCondition.ASD, SITCondition.SAD, SITCondition.HG]],
#                             visual_features, on='id', how='inner')
#         # audio_features['id'] = audio_features['id'].astype('string')
#         features = pd.merge(features, audio_features, on='id', how='inner')
#         print('Saving audiovisual features...')
#         print(set(visual_features['id'].unique()).difference(set(audio_features['id'].unique())))
#         features.to_csv(self._output_filepath, index=False)
#
#
# if __name__ == '__main__':
#     for dataset in initialize_active_datasets().values():
#         openface_features_path = Path(dataset.processed / 'combined_openface_features.csv')
#         if not openface_features_path.is_file():
#             combiner = OpenFaceFeaturePreparator(dataset, openface_features_path)
#             combiner.run()
#
#         data = pd.read_csv(openface_features_path)
#         transformer = OpenFaceFeatureTransformer()
#         visual_features = transformer.fit_transform(data)
#
#         loader = Loader(dataset.processed / 'open_smile_features.csv', ['*.csv'])
#         audio_feature_files = loader.load()
#
#         VERSION = '1'
#         classification_features_path = Path(dataset.processed / f'classification_features_v{VERSION}.csv')
#         feature_combiner = AudioVisualFeatureCombiner(visual_features,
#                                                       audio_feature_files,
#                                                       dataset.label_fn(),
#                                                       classification_features_path)
#         feature_combiner.run()
