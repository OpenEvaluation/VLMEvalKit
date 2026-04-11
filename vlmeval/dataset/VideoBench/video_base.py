from abc import abstractmethod
from ...smp import *


class VideoBaseDataset:

    MODALITY = "VIDEO"

    def __init__(self, dataset="MMBench-Video", pack=False, nframe=0, fps=-1):
        try:
            import decord
        except Exception as e:
            logging.critical(f"{type(e)}: {e}")
            logging.critical("Please install decord via `pip install decord`.")

        self.dataset_name = dataset
        ret = self.prepare_dataset(dataset)
        assert ret is not None
        lmu_root = LMUDataRoot()
        self.frame_root = osp.join(lmu_root, "images", dataset)
        os.makedirs(self.frame_root, exist_ok=True)
        self.frame_tmpl = "frame-{}-of-{}.jpg"
        self.frame_tmpl_fps = "frame-{}-of-{}-{}fps.jpg"

        self.data_root = ret["root"]
        self.data_file = ret["data_file"]
        self.data = load(self.data_file)
        if "index" not in self.data:
            self.data["index"] = np.arange(len(self.data))

        assert "question" in self.data and "video" in self.data
        videos = list(set(self.data["video"]))
        videos.sort()
        self.videos = videos
        self.pack = pack
        self.nframe = nframe
        self.fps = fps
        if self.fps > 0 and self.nframe > 0:
            raise ValueError("fps and nframe should not be set at the same time")
        if self.fps <= 0 and self.nframe <= 0:
            raise ValueError("fps and nframe should be set at least one valid value")

        self._tos_client_instance = None

    def __len__(self):
        return len(self.videos) if self.pack else len(self.data)

    def __getitem__(self, idx):
        if self.pack:
            assert idx < len(self.videos)
            sub_data = self.data[self.data["video"] == self.videos[idx]]
            return sub_data
        else:
            assert idx < len(self.data)
            return dict(self.data.iloc[idx])

    def frame_paths(self, video):
        frame_root = osp.join(self.frame_root, video)
        os.makedirs(frame_root, exist_ok=True)
        return [
            osp.join(frame_root, self.frame_tmpl.format(i, self.nframe))
            for i in range(1, self.nframe + 1)
        ]

    def frame_paths_fps(self, video, num_frames):
        frame_root = osp.join(self.frame_root, video)
        os.makedirs(frame_root, exist_ok=True)
        return [
            osp.join(frame_root, self.frame_tmpl_fps.format(i, num_frames, self.fps))
            for i in range(1, num_frames + 1)
        ]

    # ------------------------------------------------------------------
    # Core frame extraction with optional TOS upload
    # ------------------------------------------------------------------

    @property
    def _should_upload_to_tos(self):
        return os.environ.get('VLMEVAL_SAVE_FRAMES_TO_TOS', '').lower() in ('1', 'true')

    def _get_tos_client(self):
        if self._tos_client_instance is None:
            from vlmeval.smp.tos import TosUploadClient
            load_env()
            self._tos_client_instance = TosUploadClient(
                bucket_name='vlmeval-data',
                ak=os.environ['VLMEVAL_DATA_TOS_AK']
            )
        return self._tos_client_instance

    def _tos_frame_urls(self, frame_paths, cache_key):
        """Construct the expected TOS web URLs for a set of frame paths."""
        TOS_URL_BASE = "https://tosv.byted.org/obj/vlmeval-data/"
        tos_prefix = f"video_frames/{self.dataset_name}/{cache_key}"
        return [
            f"{TOS_URL_BASE}{tos_prefix}/{osp.basename(p)}"
            for p in frame_paths
        ]

    def _all_tos_urls_accessible(self, urls):
        """Return True if every URL responds with HTTP 200 on a HEAD request."""
        import requests
        try:
            for url in urls:
                resp = requests.head(url, timeout=5)
                if resp.status_code != 200:
                    return False
            return True
        except Exception:
            return False

    def _upload_frames_to_tos(self, frame_paths, cache_key):
        TOS_URL_BASE = "https://tosv.byted.org/obj/vlmeval-data/"
        tos_prefix = f"video_frames/{self.dataset_name}/{cache_key}"

        frame_dir = osp.dirname(frame_paths[0]) if frame_paths else None
        if self.nframe > 0 and self.fps < 0:
            marker_name = f'.tos_uploaded_nframe{self.nframe}'
        else:
            marker_name = f'.tos_uploaded_fps{self.fps}'

        if frame_dir and osp.exists(osp.join(frame_dir, marker_name)):
            return [
                f"{TOS_URL_BASE}{tos_prefix}/{osp.basename(p)}"
                for p in frame_paths
            ]

        try:
            client = self._get_tos_client()
            for p in frame_paths:
                obj_key = f"{tos_prefix}/{osp.basename(p)}"
                client.upload_local_file(p, obj_key)
            if frame_dir:
                with open(osp.join(frame_dir, marker_name), 'w') as f:
                    f.write('done\n')
        except Exception as e:
            logging.warning(f"Failed to upload frames to TOS: {e}. Using local paths.")
            return frame_paths

        return [
            f"{TOS_URL_BASE}{tos_prefix}/{osp.basename(p)}"
            for p in frame_paths
        ]

    def _save_video_frames_core(self, vid_path, cache_key, lock_timeout=30,
                                post_process_fn=None, skip_save=False,
                                frame_paths_nframe=None, frame_paths_fps=None):
        """Core frame extraction, caching, and optional TOS upload.

        Args:
            vid_path: absolute path to the video file.
            cache_key: key used for frame cache directory.
            lock_timeout: portalocker lock timeout in seconds.
            post_process_fn: optional callable(PIL.Image) -> PIL.Image applied before saving.
            skip_save: if True, compute indices/video_info without decoding frames.
            frame_paths_nframe: override frame paths for nframe mode.
            frame_paths_fps: override frame paths for fps mode.

        Returns:
            (frame_paths, indices, video_info) where frame_paths may be TOS URLs
            when VLMEVAL_SAVE_FRAMES_TO_TOS is enabled.
        """
        import decord
        vid = decord.VideoReader(vid_path)
        video_info = {'fps': vid.get_avg_fps(), 'n_frames': len(vid)}

        if self.nframe > 0 and self.fps < 0:
            step_size = len(vid) / (self.nframe + 1)
            indices = [int(i * step_size) for i in range(1, self.nframe + 1)]
            frame_paths = frame_paths_nframe if frame_paths_nframe else self.frame_paths(cache_key)
        elif self.fps > 0:
            total_duration = video_info['n_frames'] / video_info['fps']
            required_frames = int(total_duration * self.fps)
            step_size = video_info['fps'] / self.fps
            indices = [int(i * step_size) for i in range(required_frames)]
            frame_paths = frame_paths_fps if frame_paths_fps else self.frame_paths_fps(cache_key, len(indices))
        else:
            raise ValueError("Either nframe or fps must be set")

        if skip_save:
            return frame_paths, indices, video_info

        if self._should_upload_to_tos:
            tos_urls = self._tos_frame_urls(frame_paths, cache_key)
            if self._all_tos_urls_accessible(tos_urls):
                return tos_urls, indices, video_info

        flag = np.all([osp.exists(p) for p in frame_paths])
        if not flag:
            lock_path = osp.splitext(vid_path)[0] + '.lock'
            with portalocker.Lock(lock_path, 'w', timeout=lock_timeout):
                if not np.all([osp.exists(p) for p in frame_paths]):
                    images = [vid[i].asnumpy() for i in indices]
                    images = [Image.fromarray(arr) for arr in images]
                    if post_process_fn:
                        images = [post_process_fn(im) for im in images]
                    for im, pth in zip(images, frame_paths):
                        if not osp.exists(pth):
                            im.save(pth)

        if self._should_upload_to_tos:
            frame_paths = self._upload_frames_to_tos(frame_paths, cache_key)

        return frame_paths, indices, video_info

    def save_video_frames(self, video):
        vid_path = osp.join(self.data_root, video + ".mp4")
        frame_paths, _, _ = self._save_video_frames_core(vid_path, video)
        return frame_paths

    # Return a list of dataset names that are supported by this class, can override
    @classmethod
    def supported_datasets(cls):
        return [
            "MMBench-Video",
            "Video-MME",
            "MVBench",
            "MVBench_MP4",
            "LongVideoBench",
            "WorldSense",
            "VDC",
            "MovieChat1k",
        ]

    # Given the prediction file, return the evaluation results in the format of a dictionary or pandas dataframe
    @abstractmethod
    def evaluate(self, eval_file, **judge_kwargs):
        pass

    @abstractmethod
    def build_prompt(self, idx):
        pass

    @abstractmethod
    def prepare_dataset(self, dataset):
        # The prepare_dataset function should return a dictionary containing:
        # `root` (directory that containing video files)
        # `data_file` (the TSV dataset file)
        pass

    def prepare_tsv(self, url, file_md5=None):
        data_root = LMUDataRoot()
        os.makedirs(data_root, exist_ok=True)
        update_flag = False
        file_name_legacy = url.split("/")[-1]
        file_name = f"{self.dataset_name}.tsv"
        data_path_legacy = os.path.join(data_root, file_name_legacy)
        data_path = os.path.join(data_root, file_name)

        self.data_path = data_path
        if os.path.exists(data_path):
            if file_md5 is None or md5(data_path) == file_md5:
                pass
            else:
                warnings.warn(
                    f"The tsv file {data_path} is in {data_root}, but the md5 does not match, will re-download"
                )
                download_file(url, data_path)
                update_flag = True
        else:
            if os.path.exists(data_path_legacy) and (
                file_md5 is None or md5(data_path_legacy) == file_md5
            ):
                warnings.warn(
                    "Due to a modification in #1055, the local target file name has changed. "
                    f"We detected the tsv file with legacy name {data_path_legacy} exists and will do the rename. "
                )
                import shutil

                shutil.move(data_path_legacy, data_path)
            else:
                download_file(url, data_path)
                update_flag = True

        if file_size(data_path, "GB") > 1:
            local_path = data_path.replace(".tsv", "_local.tsv")
            if (
                not os.path.exists(local_path)
                or os.environ.get("FORCE_LOCAL", None)
                or update_flag
            ):
                from ..tools import LOCALIZE

                LOCALIZE(data_path, local_path)
            data_path = local_path
        return load(data_path)

    @abstractmethod
    def inference(self, model, sample):
        pass

    def with_inferencer(self):
        return not getattr(self.inference, '__isabstractmethod__', False)
