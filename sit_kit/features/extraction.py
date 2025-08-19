import pandas as pd
import logging

from tqdm import tqdm
from pathlib import Path

from mbp.feature_extraction.open_face import OpenFaceFeatureExtractor
from mbp.feature_extraction.open_smile import OpenSmileFeatureExtractor

from sit_kit.data.data_objects import SIT_PARTS, SITVersion
from sit_kit.data.loader import DatasetLoader
from sit_kit.data.datasets import initialize_active_datasets

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%d-%b-%y %H:%M:%S',
    level=logging.NOTSET
)


def extract_open_face_features(data: pd.DataFrame, output_dir: Path):
    logging.info(f'Extracting OpenFace features...')
    output_dir.mkdir(exist_ok=True, parents=True)
    extractor = OpenFaceFeatureExtractor(output_dir,
                                         correct_timespan=True,
                                         aus=True,
                                         au_static=True,
                                         pose=True,
                                         tracked=False,
                                         gaze=True)

    for video_path in tqdm(data['path']):
        extractor.run(video_path)

def extract_features_for_participant(participant_videos: pd.DataFrame,
                                     feature_extractor,
                                     dataset_version: type[SITVersion]
                                     ) -> pd.DataFrame:
    all_features = []
    for ind, row in participant_videos:  # todo index needed???
        parts = SIT_PARTS[dataset_version][row['clip']]

        # Extracting features only from parts, where participant speaks
        parts = [part for part in parts if part.speaker == 'participant']
        for part in parts:
            filepath = feature_extractor.run(row['path'],
                                             start=part.start,
                                             end=part.end)
            features = pd.read_csv(filepath)
            filepath.unlink()
            features['part'] = part.name
            features['id'] = row['id']
            all_features.append(features)

    return pd.concat(all_features).reset_index()


def extract_features(data, output_dir, dataset_version: type[SITVersion]):
    feature_extractor = OpenSmileFeatureExtractor(output_dir)

    for participant_id in tqdm(data['id'].unique()):
        output_filepath = output_dir / f'{participant_id}.csv'
        if output_filepath.is_file():
            continue
        try:
            participant_videos = (data[data['id'] == participant_id]
                                  .sort_values(by='path')
                                  .iterrows())
            features = extract_features_for_participant(participant_videos,
                                                        feature_extractor,
                                                        dataset_version)
            features.to_csv(output_filepath, index=False)
        except Exception as e:
            logging.error(f'Error processing video: {participant_id}')
            logging.error(f'Error message: {e}')

def extract_open_smile_features(data: pd.DataFrame,
                                output_dir: Path,
                                dataset_version: type[SITVersion]):
    logging.info(f'Extracting OpenSmile features...')
    output_dir.mkdir(exist_ok=True, parents=True)
    extract_features(data, output_dir, dataset_version)


if __name__ == '__main__':
    for dataset in initialize_active_datasets().values():
        logging.info(f'Extracting features for: {dataset.name}...')
        loader = DatasetLoader(dataset)
        data = loader.load()
        extract_open_face_features(data,
                                   dataset.processed / 'open_face_features')
        extract_open_smile_features(data,
                                    dataset.processed / 'open_smile_features',
                                    dataset.sit_version)