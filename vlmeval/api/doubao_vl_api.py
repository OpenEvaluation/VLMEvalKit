from vlmeval.smp import *
import os
import time
import hashlib
from vlmeval.api.base import BaseAPI
from volcenginesdkarkruntime import Ark
import threading

VIDEO_CACHE_FILE = osp.join(LMUDataRoot(), 'video_file_cache_volc.json')
LOCK = threading.Lock()


class DoubaoVLWrapper(BaseAPI):

    def __init__(self,
                 model: str = '',
                 key: str = None,
                 retry: int = 5,
                 verbose: bool = False,
                 system_prompt: str = None,
                 temperature: float = 0,
                 timeout: int = 60,
                 max_tokens: int = 4096,
                 api_base: str = 'https://ark.cn-beijing.volces.com/api/v3',
                 img_size: int = -1,
                 compress: str = None,
                 detail: str = None,
                 batch_api: bool = False,
                 image_pixel_limit: dict = None,
                 **kwargs):

        self.model = model  # This variable is unused
        self.cur_idx = 0
        self.fail_msg = 'Failed to obtain answer via API. '
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.batch_api = batch_api
        self.detail = detail
        assert self.detail in ['low', 'high', 'xhigh', None]
        if image_pixel_limit is not None:
            assert isinstance(image_pixel_limit, dict), image_pixel_limit
            assert isinstance(image_pixel_limit.get('min_pixels', None), int), image_pixel_limit
            assert isinstance(image_pixel_limit.get('max_pixels', None), int), image_pixel_limit
        self.image_pixel_limit = image_pixel_limit

        if key is None:
            assert 'DOUBAO_VL_KEY' in os.environ, 'You may need to set the env variable DOUBAO_VL_KEY to use DOUBAO_VL.'
            key = os.environ.get('DOUBAO_VL_KEY', None)
        assert key is not None, 'Please set the environment variable DOUBAO_VL_KEY. '
        self.key = key

        assert api_base is not None, 'Please set the variable API_BASE. '
        self.api_base = api_base
        self.timeout = timeout
        self.img_size = img_size
        self.compress = compress

        super().__init__(retry=retry, system_prompt=system_prompt, verbose=verbose, **kwargs)

        # Models that require an EP
        # assert self.model in ['Doubao-1.5-vision-pro', 'doubao-1-5-thinking-vision-pro-250428']
        EP_KEY = 'DOUBAO_VL_ENDPOINT' + '_' + self.model.replace('.', '_').replace('-', '_').upper()
        endpoint = os.getenv(EP_KEY, None)

        if endpoint is not None:
            self.endpoint = endpoint
        else:
            self.logger.warning(
                f'Endpoint for model {model} is not set (can be set w. environment var {EP_KEY}. '
                f'By default, we will use the model name {model} as the EP if not set. '
            )
            self.endpoint = model

        self.client = Ark(
            api_key=self.key,
            base_url=self.api_base,
            timeout=self.timeout
        )

        if osp.exists(VIDEO_CACHE_FILE):
            try:
                raw_cache = load(VIDEO_CACHE_FILE)
                self._video_file_cache = self._migrate_cache(raw_cache)
            except Exception as e:
                print(f'Error loading video file cache: {type(e)} {str(e)}')
                self._video_file_cache = {}
        else:
            self._video_file_cache = {}

        self.logger.info(f'Using API Base: {self.api_base}; End Point: {self.endpoint}; API Key: {self.key}')

    def dump_image(self, line, dataset):
        """Dump the image(s) of the input line to the corresponding dataset folder.

        Args:
            line (line of pd.DataFrame): The raw input line.
            dataset (str): The name of the dataset.

        Returns:
            str | list[str]: The paths of the dumped images.
        """
        ROOT = LMUDataRoot()
        assert isinstance(dataset, str)

        from vlmeval.dataset import img_root_map
        img_root = os.path.join(ROOT, 'images', img_root_map(dataset) if dataset in img_root_map(dataset) else dataset)
        os.makedirs(img_root, exist_ok=True)
        if 'image' in line:
            if isinstance(line['image'], list):
                tgt_path = []
                assert 'image_path' in line
                for img, im_name in zip(line['image'], line['image_path']):
                    path = osp.join(img_root, im_name)
                    if not read_ok(path):
                        decode_base64_to_image_file(img, path)
                    tgt_path.append(path)
            else:
                tgt_path = osp.join(img_root, f"{line['index']}.png")
                if not read_ok(tgt_path):
                    decode_base64_to_image_file(line['image'], tgt_path)
                tgt_path = [tgt_path]
        else:
            assert 'image_path' in line
            tgt_path = toliststr(line['image_path'])

        return tgt_path

    def use_custom_prompt(self, dataset_name):
        if dataset_name == 'MathVerse_MINI_Vision_Only':
            return True
        else:
            return False

    def build_prompt(self, line, dataset: str) -> list[dict[str, str]]:

        if dataset in {'MathVerse_MINI_Vision_Only'}:
            return self. _build_mathVerse_mini_vision_only_prompt(line, dataset)
        raise ValueError(f'Unsupported dataset: {dataset}')

    def _build_mathVerse_mini_vision_only_prompt(self, line, dataset=None):
        assert self.use_custom_prompt(dataset)
        assert dataset is None or isinstance(dataset, str)

        tgt_path = self.dump_image(line, dataset)

        question = line['question']

        # remove 'directly' from the prompt, so the model will answer the question in Chain-of-Thought (CoT) manner
        prompt = question.replace('directly', '', 1)

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))
        return msgs

    def prepare_inputs(self, inputs):
        img_kwargs = {}
        if self.image_pixel_limit is not None:
            img_kwargs['image_pixel_limit'] = self.image_pixel_limit
        elif self.detail is not None:
            img_kwargs['detail'] = self.detail
        oai_messages = self.message_to_openai_message(inputs, **img_kwargs)
        if self.img_size > 0 or self.compress is not None:
            for item in oai_messages:
                if isinstance(item['content'], list):
                    for content_item in item['content']:
                        if content_item['type'] == 'image_url':
                            content_item['image_url'] = self._compress_openai_image_url_struct(
                                content_item['image_url'], target_size=self.img_size, compress=self.compress)
        return oai_messages

    def _video_cache_key(self, video_path, fps):
        abs_path = os.path.abspath(video_path)
        mtime = os.path.getmtime(abs_path)
        raw = f'{abs_path}|{mtime}|{fps}'
        return hashlib.md5(raw.encode()).hexdigest()

    @staticmethod
    def _migrate_cache(raw_cache):
        """Convert old format {key: file_id_str} to new format {key: {file_id, last_used}}."""
        migrated = {}
        for k, v in raw_cache.items():
            if isinstance(v, str):
                migrated[k] = {'file_id': v, 'last_used': 0}
            elif isinstance(v, dict) and 'file_id' in v:
                migrated[k] = v
        return migrated

    @staticmethod
    def _get_cache_file_id(entry):
        if isinstance(entry, str):
            return entry
        return entry['file_id']

    @staticmethod
    def _is_file_quota_exceeded(err):
        return 'FileQuotaExceeded' in str(err)

    def _save_cache(self):
        with LOCK:
            dump(self._video_file_cache, VIDEO_CACHE_FILE)

    def _evict_lru_file(self):
        """Delete the least-recently-used file to free remote storage quota.

        Prefers evicting from local cache (by last_used). Falls back to
        listing remote files and deleting the one with the oldest created_at.
        """
        if self._video_file_cache:
            lru_key = min(
                self._video_file_cache,
                key=lambda k: self._video_file_cache[k].get('last_used', 0),
            )
            entry = self._video_file_cache.pop(lru_key)
            file_id = self._get_cache_file_id(entry)
            self._save_cache()
            try:
                self.client.files.delete(file_id)
                self.logger.info(f'Evicted LRU cached file: file_id={file_id}')
            except Exception as e:
                self.logger.warning(f'Failed to delete remote file {file_id}: {e}')
            return

        self.logger.info('Local cache empty, listing remote files to evict oldest...')
        try:
            page = self.client.files.list(purpose='user_data', order='asc', limit=1)
            oldest = next(iter(page.data), None) if hasattr(page, 'data') else None
            if oldest is None:
                for f in page:
                    oldest = f
                    break
            if oldest is not None:
                self.client.files.delete(oldest.id)
                self.logger.info(f'Evicted oldest remote file: file_id={oldest.id}')
            else:
                self.logger.warning('No remote files found to evict')
        except Exception as e:
            self.logger.warning(f'Failed to evict remote file: {e}')

    def upload_video(self, video_path, fps=1.0):
        cache_key = self._video_cache_key(video_path, fps)

        if cache_key in self._video_file_cache:
            file_id = self._get_cache_file_id(self._video_file_cache[cache_key])
            try:
                info = self.client.files.retrieve(file_id)
                if info.status == 'active':
                    self.logger.info(f'Reusing cached file_id={file_id} for {video_path}')
                    self._video_file_cache[cache_key] = {
                        'file_id': file_id, 'last_used': time.time(),
                    }
                    self._save_cache()
                    return file_id
            except Exception:
                pass

        max_evict_retries = 100
        for attempt in range(max_evict_retries + 1):
            try:
                self.logger.info(f'Uploading video: {video_path} (fps={fps})')
                with open(video_path, 'rb') as f:
                    file_obj = self.client.files.create(
                        file=f,
                        purpose='user_data',
                        preprocess_configs={'video': {'fps': fps}},
                    )
                self.logger.info(f'Uploaded file_id={file_obj.id}, waiting for processing...')
                file_obj = self.client.files.wait_for_processing(
                    id=file_obj.id, poll_interval=3.0, max_wait_seconds=600,
                )
                if file_obj.status != 'active':
                    raise RuntimeError(
                        f'Video file processing failed: file_id={file_obj.id}, status={file_obj.status}'
                    )
                self.logger.info(f'Video ready: file_id={file_obj.id}')
                self._video_file_cache[cache_key] = {
                    'file_id': file_obj.id, 'last_used': time.time(),
                }
                self._save_cache()
                return file_obj.id
            except Exception as err:
                if self._is_file_quota_exceeded(err) and attempt < max_evict_retries:
                    self.logger.warning(
                        f'File storage quota exceeded, evicting LRU file '
                        f'(attempt {attempt + 1}/{max_evict_retries})'
                    )
                    self._evict_lru_file()
                    continue
                raise

    @staticmethod
    def _has_video(inputs):
        return any(
            isinstance(msg, dict) and msg.get('type') == 'video'
            for msg in inputs
        )

    def prepare_inputs_responses(self, inputs):
        """Build the input list for the Responses API, converting video to input_file via Files API."""
        img_kwargs = {}
        if self.image_pixel_limit is not None:
            img_kwargs['image_pixel_limit'] = self.image_pixel_limit
        elif self.detail is not None:
            img_kwargs['detail'] = self.detail

        content_list = []
        for msg in inputs:
            if msg['type'] == 'text':
                content_list.append({'type': 'input_text', 'text': msg['value']})
            elif msg['type'] == 'image':
                img_item = {'type': 'input_image', 'image_url': self._openai_image_url_struct(msg['value'])['url']}
                if self.detail is not None:
                    img_item['detail'] = self.detail
                if self.image_pixel_limit is not None:
                    img_item['image_pixel_limit'] = self.image_pixel_limit
                content_list.append(img_item)
            elif msg['type'] == 'video':
                fps = msg.get('fps', 1.0)
                file_id = self.upload_video(msg['value'], fps=fps)
                content_list.append({'type': 'input_video', 'file_id': file_id})

        resp_input = [{'role': 'user', 'content': content_list}]
        if self.system_prompt is not None:
            resp_input.insert(0, {'role': 'system', 'content': self.system_prompt})
        return resp_input

    @staticmethod
    def parse_ark_err_code(msg):
        splitor = " - {"
        splits = msg.split(splitor)
        err_code = int(splits[0].lower().split('error code:')[1].strip())
        return err_code

    def generate_inner(self, inputs, **kwargs) -> str:

        has_video = self._has_video(inputs)
        temperature = kwargs.pop('temperature', self.temperature)
        max_tokens = kwargs.pop('max_tokens', self.max_tokens)

        ret_code = -1
        answer = self.fail_msg
        response = None

        if has_video:
            resp_input = self.prepare_inputs_responses(inputs)
            thinking_cfg = kwargs.pop('thinking', {'type': 'enabled'})
            reasoning_cfg = None
            if 'reasoning_effort' in kwargs:
                reasoning_cfg = {'effort': kwargs.pop('reasoning_effort')}
            elif 'reasoning' not in kwargs:
                reasoning_cfg = {'effort': 'high'}
            if 'reasoning' in kwargs:
                reasoning_cfg = kwargs.pop('reasoning')
            payload = dict(
                model=self.endpoint,
                input=resp_input,
                max_output_tokens=max_tokens,
                temperature=temperature,
                thinking=thinking_cfg,
            )
            if reasoning_cfg is not None:
                payload['reasoning'] = reasoning_cfg
            try:
                response = self.client.responses.create(**payload)
                reasoning_text = ''
                output_text = ''
                for item in response.output:
                    if item.type == 'reasoning':
                        for s in item.summary:
                            reasoning_text += s.text
                    elif item.type == 'message':
                        for c in item.content:
                            if c.type == 'output_text':
                                output_text += c.text
                if reasoning_text:
                    answer = f'<think>{reasoning_text.strip()}</think>{output_text.strip()}'
                else:
                    answer = output_text.strip()
                ret_code = 0
            except Exception as err:
                self.logger.error(f'{type(err)}: {err}')
                self.logger.error(response.text if hasattr(response, 'text') else response)
                answer = str(err)
                ret_code = self.parse_ark_err_code(answer)
        else:
            input_msgs = self.prepare_inputs(inputs)
            if 'reasoning_effort' not in kwargs:
                kwargs['reasoning_effort'] = 'high'
            if 'thinking' not in kwargs:
                kwargs['thinking'] = {'type': 'enabled'}
            payload = dict(
                model=self.endpoint,
                messages=input_msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs)
            try:
                if self.batch_api:
                    response = self.client.batch.chat.completions.create(**payload)
                else:
                    response = self.client.chat.completions.create(**payload)
                msg = response.choices[0].message
                if getattr(msg, 'reasoning_content', None) is not None:
                    answer = f'<think>{msg.reasoning_content.strip()}</think>{msg.content.strip()}'
                else:
                    answer = msg.content.strip()
                ret_code = 0
            except Exception as err:
                self.logger.error(f'{type(err)}: {err}')
                self.logger.error(response.text if hasattr(response, 'text') else response)
                answer = str(err)
                ret_code = self.parse_ark_err_code(answer)

        return ret_code, answer, response


class DoubaoVL(DoubaoVLWrapper):

    def generate(self, message, dataset=None):
        return super(DoubaoVL, self).generate(message)


class DoubaoArkDemo(DoubaoVL):

    def __init__(self, *args, **kwargs):
        assert 'ARK_API_KEY' in os.environ, 'Please set the environment variable ARK_API_KEY.'
        assert 'ARK_API_MODEL' in os.environ, 'Please set the environment variable ARK_API_MODEL.'
        kwargs['key'] = os.environ['ARK_API_KEY']
        kwargs['model'] = os.environ['ARK_API_MODEL']
        if 'ARK_API_BASE' in os.environ:
            kwargs['api_base'] = os.environ['ARK_API_BASE']
        super().__init__(*args, **kwargs)


if __name__ == '__main__':
    model = DoubaoArkDemo(verbose=True)
    inputs = [
        {'role': 'user', 'type': 'image', 'value': './assets/apple.jpg'},
        {'role': 'user', 'type': 'text', 'value': '请详细描述一下这张图片。'},
    ]
    code, answer, resp = model.generate_inner(inputs)
    print(code, answer, resp)

    # Video understanding example (Files API upload)
    video_inputs = [
        {'role': 'user', 'type': 'video', 'value': './assets/008.mp4', 'fps': 1},
        {'role': 'user', 'type': 'text', 'value': '请描述视频中的内容。'},
    ]
    code, answer, resp = model.generate_inner(video_inputs)
    print(code, answer, resp)
