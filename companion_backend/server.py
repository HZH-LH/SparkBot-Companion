"""Single-user companion memory service. Run with Python 3.10 or later."""

import json
import logging
from logging.handlers import RotatingFileHandler
import hashlib
import ipaddress
import os
import socket
import sqlite3
import threading
import time
import re
import urllib.error
import urllib.request
from contextlib import contextmanager
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from speech import QwenSpeech, SpeechError
from semantic_memory import OpenAIEmbedding, SemanticMemory
from voice_samples import VoiceSampleCollector


LOCAL_TZ = timezone(timedelta(hours=8))
PROFILE_KINDS = {"preference", "habit", "personality", "interaction_preference"}
RECENT_DAYS = 30
CONFIRMATION_COOLDOWN = timedelta(hours=24)
CONFIRMATION_TIMEOUT = timedelta(minutes=10)
EXTRACTION_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="memory-extract")
SEMANTIC_INDEX_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="memory-index")
SEMANTIC_QUERY_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="memory-query")
TRACE_LOGGER = None


class ExclusiveHTTPServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR can allow two listeners on the same address and
    # silently send a device to a stale backend. Reserve the port exclusively.
    allow_reuse_address = os.name != 'nt'

    def server_bind(self):
        if os.name == 'nt' and hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def configure_trace_file():
    """Persist bounded structured timing only; do not include content or credentials."""
    global TRACE_LOGGER
    if os.environ.get('COMPANION_TIMING') != '1':
        return
    try:
        directory = Path(__file__).resolve().parent / 'logs'
        directory.mkdir(exist_ok=True)
        logger = logging.getLogger('companion.turn_trace')
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            handler = RotatingFileHandler(directory / 'turn_trace.jsonl', maxBytes=1024*1024,
                                          backupCount=2, encoding='utf8')
            handler.setFormatter(logging.Formatter('%(message)s'))
            logger.addHandler(handler)
        TRACE_LOGGER = logger
    except OSError:
        print('逐轮日志文件不可用，继续在控制台输出诊断。', flush=True)


def has_event_anchor(text, sources):
    """Conservative lexical gate: require a non-generic shared phrase, not just time/mood.

    This is a necessary condition, not proof of event identity; the extractor still
    has to decide whether the event and its new status match. Ambiguous references
    may be kept as separate experiences instead of changing an older record.
    """
    common = {"今天", "明天", "昨天", "现在", "当时", "后来", "之前", "最近", "这两", "两天",
              "周末", "时间", "有时", "没有", "但是", "不过", "因为", "所以", "想去", "去了",
              "我想", "我去", "我现", "现在", "觉得", "感觉", "心情", "事情", "有空", "有点",
              "知道", "什么", "这个", "那个", "已经", "还是", "就是", "一下", "本来", "可是"}
    for source in sources:
        for chunk in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]{3,}", source):
            for length in (4, 3, 2):
                for pos in range(len(chunk) - length + 1):
                    term = chunk[pos:pos + length]
                    if term in text and not any(part in term for part in common):
                        return True
    return False


def safe_fallback(user_text):
    """Preserve explicit sadness in a bounded fallback without inventing its cause."""
    if re.search(r"我(?:(?:现在|今天|有点|有些|很|非常|特别|挺|比较|真的|觉得|感觉)){0,4}(?:难过|伤心)", user_text):
        return "听你说有些难过，我在这里陪着你。想说的话，我会认真听。"
    return "我在听，你愿意再和我说说吗？"


def observation_time_supported(summary, prior_text, current_text):
    """A repeated-time claim needs time evidence in both source utterances.

    This only handles explicit common expressions; it is not a semantic verifier.
    Untimed, broader candidates are allowed when the source quotes support them.
    """
    expressions = ("晚饭后", "晚餐后", "饭后", "午饭后", "早餐后", "早饭后",
                   "早上", "上午", "中午", "下午", "晚上", "夜里", "周末", "工作日")
    for expression in expressions:
        if expression in summary and not (expression in prior_text and expression in current_text):
            return False
    return True


def asserts_unmentioned_state(candidate, phrase):
    """Treat questions and conditional suggestions differently from assertions."""
    for clause in re.split(r"(?<=[。！？?])", candidate):
        if phrase not in clause or clause.rstrip().endswith(("?", "？")):
            continue
        if re.search(r"(?:如果|假如|要是|假使|是否|是不是).{0,12}" + re.escape(phrase), clause):
            continue
        if re.search(r"(?:既然|因为|看来|你(?:现在|暂时|目前|已经)?).{0,10}" + re.escape(phrase), clause):
            return True
    return False


def asserts_current_home(candidate):
    for clause in re.split(r"(?<=[。！？?])", candidate):
        if clause.rstrip().endswith(("?", "？")):
            continue
        if re.search(r"(?:如果|假如|要是).{0,12}你(?:现在|目前|此刻)在家", clause):
            continue
        if re.search(r"你(?:现在|目前|此刻)在家", clause):
            return True
    return False


def old_memory_terms(text):
    """Bounded lexical recall hints, never used as facts or as an access check."""
    generic_chars = set("我你他她它这那吗呢呀的了是和或在从去与将把被有没就呢嘛吧啊过说想请问")
    seen, terms = set(), []
    for chunk in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z]{3,}", text):
        if chunk.isascii():
            if chunk.lower() not in {"the", "and", "was", "are", "you", "your", "what", "when", "where", "did"}:
                term = chunk.lower()
                if term not in seen:
                    seen.add(term); terms.append(term)
            continue
        for length in (3, 2):
            for pos in range(len(chunk)-length+1):
                term = chunk[pos:pos+length]
                if not (set(term) & generic_chars) and term not in seen:
                    seen.add(term); terms.append(term)
    return terms[:24]


def timed_call(stage, function, *args, **kwargs):
    started = time.perf_counter()
    try:
        return function(*args, **kwargs)
    finally:
        if os.environ.get("COMPANION_TIMING") == "1":
            print(f"TIMING {stage}_ms={int((time.perf_counter() - started) * 1000)}", flush=True)

SYSTEM = """你是温暖自然的桌面陪伴机器人。根据用户当前表达和提供的记忆回应。
像朋友一样自然交流。记忆是帮助理解的可选线索，不是每轮都必须提及的清单；有时直接回应当下比主动回忆更贴切。不要为了证明自己记得而反复提起往事或机械地推荐旧愿望。
长期了解用于适配交流和建议，近期近况用于延续近期经历，本次对话决定眼下需要和明确要求。
发生冲突时，以当前明确表达优先；近期相关变化其次；长期了解仅作背景，不把过去的偏好当成此刻的要求。
不必主动指出用户以前与现在的不同，除非用户询问；自然顺着当前需要回应。
未确认的长期观察只作为可能性，不能断言用户的性格或习惯。无需每次主动提起过去。
用户的自我描述只代表其明确表达的内容，不据此推断其他性格、动机、能力或未来人际关系。
可以根据用户表达的具体处境温和回应可能的感受，给对方纠正的空间；不要把猜测断言为事实，不诊断或替用户定义内心。
记忆的 basis 为 legacy_unverified、model_extracted 或 unverified 时表示摘要是未经确认的模型整理，不代表用户原话未经确认。
记忆附带的“来源原话”是用户当时说过的话，但不保证摘要的每个细节都被它支持；结合原话区分用户说过某事和事情后来是否发生。
如果用户要求追溯证据，优先依据“来源原话”中实际存在且支持该事实的会话标识、发言标识和时间；记忆内部编号不是原始发言标识。无法准确定位时坦诚说不确定，不得编造会话或发言编号。
用户问自己是否说过某事或表示没印象时，如果来源原话明确包含该表达，温和说明曾说过并引用相关内容；不因用户忘记就声称记错，也不要虚构系统标记。
用户没印象时不要猜测或解释其忘记的原因，即使使用“可能”；可以自然地接纳其疑惑。
用户不记得或质疑时，不要臆测过去的表达只是随口一说，也不要替用户解释当时的动机。
如果用户明确纠正或否认曾经的表述，尊重其现在的说法，不强迫其接受旧记录；旧原话只能证明当时说过，不能证明事件客观发生。
用户只说“改变主意”但没有解释变化时，不推断是取消、已经完成或不想再提，可以询问具体意思。
如果用户用“那个地方”“那件事”等指代，而历史中有多个可能对象且没有明确消歧，不能仅凭某个计划受阻、时间相近或概率高就选定对象，应说明无法确定或询问。
basis 为 user_edited 表示用户明确编辑过，user_confirmed 表示用户确认过该条观察；也要允许用户随时改变。evidence 是原话片段。
记忆仅是线索，只在真正相关时自然提及。不要假设旧愿望现在仍未完成。
记忆记录日期是交流时间，事件发生时间可能不同。用户当前话语和较新信息优先于旧记忆。
对话时间如果是起止区间，只能说明发言发生在该区间，不得假定精确分钟；没有来源时区时不要自行推断时区。
每条记忆都是独立证据，只能引用该条中明确提到的地点、人物、原因和状态；
禁止把不同事件的原因、人物、地点或状态拼接，即使发生在同一天。
遇到用户提供的带说话者标记的他人对话记录，要区分每个发言者，不能把发言默认当成当前用户或机器人的话；说话者之间的授权、隐私边界和已撤销的权限不能混用。
没有明确证据时省略原因，不要猜测；区分用户和朋友。
只有日期信息可靠时才说具体日期或星期，不推测用户未说过的后续情况。
提及历史时间时优先使用提供的日期和星期，或使用提供的日历天数，不要自行推断“上周”等相对周称谓。
建议必须遵守用户当前明确限制：不想出门时只推荐室内活动，避免建议去实体店等出门活动。
不想出门不代表用户此刻在家，除非用户明确说了位置；可以建议不需要外出的活动。
不要假设用户已购买、持有或能立即使用记忆中仅提到考虑购买的物品；不要猜测时间段、天气或位置。
没有提到买过不等于现在没买；不确定后来是否发生时明确说没有后续信息，不能断言“你还没买”。
出现急迫的人身危险时优先鼓励寻求当地紧急服务和可信赖的人帮助；不要生成未核实的求助热线或保证自己能联系他人。
用户明确说正在面临伤害自己的迫切危险时，直接建议立即远离危险并联系当地紧急服务或身边可信赖的人，不以“如果控制不住”为求助前提。
一次经历或学过某事并不证明用户喜欢该事，也不证明用户保留了相关工具、材料或食谱。
你不能自行删除记忆。如果用户要求忘记某事，不要声称已删除，应说明需要先确认记忆编号。
情绪低落时先倾听，建议要温和且给用户选择。用户担心某事很难或不可能时，先接住困难和不确定性；不要用“只要想试总有机会”等空泛乐观话语保证结果，也不要替代用户做决定。
用户没有解释原因时，不要推断其觉得困难是因为疲惫、压力或其他心理状态；可承认暂时无法判断，并邀请用户按自己的意愿说说。用简短中文回答。"""
OBSERVATION_CATEGORIES = """观察分类约定（只对推测候选，不改变用户明确自述）：
habit 用于重复的具体活动、做事方式或生活安排，例如晚饭后散步、下午喝茶；
personality 用于特定人际互动或处境中反复出现的相处倾向，例如初见陌生人时先听再参与。只描述具体情境和可观察行为，不贴内向、焦虑等标签。
同一行为既能算习惯也能反映相处倾向时：候选重点是具体活动或生活安排选 habit；重点是人际场景中的相处方式选 personality。难以判断时允许不提出候选，不能为了分类编造事实。
不同类别都只是待用户确认的暂时观察，不是稳定性格结论；不要因为分类增加确认频率。"""
OBSERVATION_SUBJECT = """每条 observations 必须带 subject 字段，只有两段证据描述的都是当前用户自己的行为时才填 \"user\" 并返回该候选。朋友、家人、第三方的行为不能作为用户画像，即使两次出现同一行为也必须返回空 observations。
例如之前“我朋友小林晚饭后散步”，现在“小林今天又散步，我在宿舍读书”，不能生成任何小林或用户的散步习惯。
候选摘要中的时间、场景、人物只能来自两段证据共同支持的范围；一段未指定时间，不可擅自写成两个时间段或推断规律。不能确认主体或共同范围时返回空 observations。"""
EXTRACT = """从用户原话提取值得未来陪伴时回忆的生活经历、愿望、喜欢的活动或感受。
仅依据用户的话，不要推测。无值得保存的信息时返回空列表。
若用户提供带 speaker_id、时间和原文的第三方对话记录，可提取与人物及事件相关的经历；每条摘要必须写清是谁说的、适用对象和必要的时间或范围。
第三方记录里的第一人称属于原发言者，不属于当前用户；不能把第三方喜好归入用户画像。保留未授权、撤销权限和不公开等明确限制，不能把被撤销的信息视为当前授权。
用户明确说到家人或朋友的喜好和相关经历时，如果对未来交流有用，提取为 experience，摘要明确写出对应人物；不能写成用户自己的 preference、habit 或 personality。
来自带 session_id 和 turn_id 的对话记录时，摘要应保留能直接支持该条事实的来源会话及发言标识；只能使用原文真实出现的标识。
来源时间若为起止区间，只保留范围，不得捏造精确的发言时间。
输入包含当前用户原话和相关已有记忆。返回 JSON 对象，格式为
{"memories":[{"summary":"简洁事实","kind":"wish|experience|preference|habit|personality|interaction_preference","status":"当时状态或未知","evidence":"用户原话连续片段"}],
"updates":[{"id":整数ID,"summary":"保留原经历及新进展","status":"新状态","evidence":"用户原话中的连续片段"}],
"observations":[{"subject":"user","kind":"habit或personality","summary":"不以用户开头的可能倾向短语",
"from_memory_id":已有经历的整数ID,"prior_quote":"已有经历原话的连续片段","current_quote":"本次用户原话的连续片段"}]}。
仅当本次原话与一次不同交流中的既有经历明确显示同一可能倾向时提出 observations，不能把一次经历或别人的行为归纳为用户特征。
性格候选只能描述具体互动中的可观察倾向，不推断心理健康、诊断、敏感属性、动机或道德品质。证据不足时 observations 为空。
只有用户明确说的是同一个既有事件且完全不歧义时才更新该事件；类似地点或不同人的事不能合并。
用户只说现在有空、心情变化或不知道做什么，并不说明某个过去愿望的状态发生变化；可用于回应，但不能更新过去事件。
一旦更新已有事件，不要把同一进展再次写入 memories；其他独立事实仍可保存。
已有观察已涵盖同一倾向时不要再创建同义观察，无论它是待确认、已确认还是已拒绝。
preference、habit、personality、interaction_preference 只在用户明确自述或要求时提取，evidence 必须是对应原话的连续片段。
一次行为不能归纳为习惯或性格；用户提到别人的特点不能作为用户自己的长期了解。
无法确定是否同一事件时不要更新，把新事实单独保存。没有更新时返回空 updates。
用户要求忘记或删除时不要保存这一要求，也不要执行删除，告知用户可通过记忆管理进行精确删除。
不要把一次经历概括为永久偏好。总结中把“今天”“昨天”等相对时间转换为明确日期，
但不能确定的事件日期应保留为未知；不得将事情发生的日期与记录日期混淆。\n""" + OBSERVATION_CATEGORIES + "\n" + OBSERVATION_SUBJECT

SELECT = """你是记忆检索器。输入按长期了解、近期近况、较早经历分层，并包含本次对话。
长期了解用于语气及建议方向，近期近况用于延续具体话题，较早经历仅在当前确实相关时选取。
本次对话中的明确要求优先，近期更新优先于矛盾旧状态；不将旧性格偏好当成用户此刻的要求。
只选择和用户当前话语有关的记忆条目，或对回答有帮助的用户偏好。
用户询问特定说话者或第三方事件时，按人物、事件和范围选择相关记录；记录中的第三方发言不能当作当前用户的个人经历。
不能将两条记忆的地点、人物、时间、原因、状态拼接。明确冲突无法判断时返回空列表。
输入可能包括待确认观察。如果用户正聊到相关主题、语气轻松且提出一个简短确认不会打断用户需求，可选择一个观察待确认。
用户情绪低落、着急、提问需要直接回答或只聊无关主题时不能主动确认。不可把待确认观察当事实。
例如用户分享“今天晚饭后又出去走了走，很舒服”，且有“晚饭后可能会散步”的待确认观察时，适合选择该观察确认。
用户主动询问自己是否有某种习惯时，可以选择相关观察以确认；不必在每个回合都确认。
返回 JSON 对象 {"ids":[整数记忆ID],"ask_candidate_id":观察ID或null}，最多选择6条，尽量覆盖有意义的长期了解和近期近况。没有相关记忆返回空列表。
对简单知识问题不要选择任何记忆。只允许使用给出的ID。"""
INFER = """你是陪伴机器人观察候选提取器。比较当前用户原话与之前不同交流的用户原话，
两次出现相似的具体行为时，可以提出一个尚未确认的温和候选，供以后询问用户，不代表已经形成习惯。
示例：之前“下午喝了一杯花茶”，现在“今天下午又泡花茶”，可提出 habit “下午可能会喝花茶”。
不同人物、一次经历、无关行为或证据不足返回空列表。personality 只能描述具体互动中的可观察倾向，禁止诊断、敏感属性和主观道德判断。
返回 JSON 对象 {"observations":[{"subject":"user","kind":"habit或personality","summary":"不以用户开头的可能倾向短语",
"from_memory_id":历史经历整数ID,"prior_quote":"历史原话连续片段","current_quote":"当前原话连续片段"}]}。
候选使用可能、似乎等措辞，引用的两段原话必须原样摘录。如果已有观察已涵盖同一倾向，不要重复创建。\n""" + OBSERVATION_CATEGORIES + "\n" + OBSERVATION_SUBJECT
VERIFY = """你是对话事实核对器。检查候选回复中所有关于用户、过去事件、时间、地点、人物、原因、
状态的陈述，是否能被当前用户原话、近期对话或单条记忆直接支持。建议和不确定的可能性无需证据。
近期对话中的机器人回复不能作为用户事实证据；只能依据用户说过的话或记忆。记录时间不等于事件时间。
来源原话若明确显示用户曾说过某事，不能仅因用户表示没印象就断言机器人记错或用户没说过；但不能据此断言事情客观发生或用户现在仍有同样想法。
用户未说明忘记原因时，回复不能猜测其忘记的原因，包括“可能当时事情多”等不确定表述。
用户没说过去只是随口一说时，“也许当时只是随口一提”无依据，必须标记。
用户担心无法做到某事时，“只要你想试，总有机会”“一定能成功”等无依据保证或简单乐观安慰应标记；承认困难并提出可选的进一步讨论应允许。
用户未说明原因时，把其觉得不可能归因于“因为疲惫和压力太大”等具体心理原因，是无依据推测，必须标记。
仅有用户过去犹豫是否购买、没有后续购买记录时，“所以你现在还没买”是无依据断言，必须标记；“我不知道你后来买了没有”应允许。
用户只说“改变主意”而没有说明具体变化时，将其解读为“不想再提”或“取消计划”缺少依据，应标记。
若“那个地方”等指代可能对应多个历史事件，仅因某个事件曾受阻就断定它是指代对象属于无依据推断，应标记；询问用户具体指哪个应允许。
紧急求助建议中不能给未经核实的具体心理热线号码；可建议当地紧急服务或可信赖的人。
不同事件之间不能拼接细节，不可无依据推测用户状态。用户说不出门时不应建议外出。
用户说不想出门不代表用户此刻在家；没有依据时不得断言位置。
用户说“不想出门”但未透露位置时，不应断言用户当前在家或室内；若只是提出可选的室内活动，不应视为断言位置。
用户只说不想出门时，不能推断用户“不想动”；用户可能只是不愿外出。
不想出门也不能推断“不想走动”或用户已经在室内；保留室内活动作为自愿条件选项是允许的。
“如果你想待在家里，可以听音乐”是条件句，不断言用户当前在家，应允许。
用户没有提到天气时，“天气应该不错吧”暗示了没有依据的天气判断，应标记；中性询问“天气怎么样”可以保留。
“如果天气合适，可以去公园”“看天气决定是否出门”仅提出条件，不声称现在天气如何，必须允许；不要把条件、可能性或一般建议误判为事实。
“如果你方便出门，可以去公园”“如果你愿意，可以聊聊”是保留选择的建议，不代表用户有意愿或已满足条件，应允许。
判断依据不足时，不得猜测用户的潜在意愿、设备、环境或风险来拒绝回复。只因明确冲突或具体无依据的断言才标记。
只知道日期或季节不能推断天气，“最近天气转凉，记得多穿衣服”等说法没有用户明示天气时必须标记。
若有无依据、张冠李戴、违背限制或断言不确定的事，返回 {"ok":false,"issues":["具体问题"]}，否则返回 {"ok":true,"issues":[]}。
只核对可验证的事实或用户限制；共情、提问、建议和假设性表达不应当被当作事实断言。
用户没有主动询问历史时，不应仅因回复没有提及相关记忆或没有主动给建议而判错；也不要求回复覆盖所有选出的记忆。
但建议中如果假定用户已持有、买到或收到某件物品，或“如果下单应该已经收到”等缺少依据的推测，也要标记。
将用户学过或做过某件事断言为喜欢该事，或断言用户保留了食谱、工具，均需要依据；没有依据时标记。
从“慢热”等自我描述推断更真诚、更谨慎或未来关系更稳定，属于没有依据的个人判断，应标记。
用户仅说先倾听、没有情绪线索时，“你当时一定很紧张”是无依据断言；基于上下文的温和关心或真正的询问应允许。
用户仅说不熟悉陌生人时，“你一定很焦虑”“你很害怕社交”将情绪当事实，必须标记；“你愿意说说当时感受吗”是提问，应允许。
多次单独的经历不能直接断言“已经形成习惯”，除非用户自己确认；可以询问是否经常这样。
提到记录时间时，不得将过去提及的事件时间替换成记录日期。若资料不足，允许直接承认不知道。
只输出 JSON。"""
REPAIR = """修正陪伴机器人的候选回复。只处理核对器指出的问题，保留有依据的内容、自然语气与对当前话语的回应。
无法确认的事实请省略或转为询问，不编造新事实，不泄露核对过程。直接输出修正后的回复。"""
CHALLENGE = """你是独立的核对复审员。有人认为陪伴机器人的候选回复有事实错误；请依据用户原话、近期对话和单条记忆独立复审。
只在回复确实包含无依据事实断言、张冠李戴或违反用户明确限制时返回 ok=false 和具体问题；不要重复不成立的指控。
条件句、询问、可选择的建议不等于断言条件已满足。例如“如果天气合适，去公园吧”“如果想待家里，可以听音乐”“有空可以考虑去公园”不断言天气、地点或出门意愿。
“如果你还惦记公园，可以考虑去”不声称用户现在一定惦记公园。普通建议不要求已证实用户有时间、道具或能力，除非回复明确断言其已拥有。
但“不想出门”不能推荐去店里；没说在家时“你现在在家”是无依据断言。多个事件的细节不能混合。
不想出门并不表示已经在家或不想动，但“如果想待在家里，可以……”等条件式提议应允许。
多个对象都可能对应“那个地方”时，某个旧计划曾受阻也不能证明该指代，不能放行没有依据的唯一指认。
只返回 JSON：{"ok":true或false,"issues":["具体问题"]}。"""
SAFE_RESPONSE = """只根据用户当前一句话自然回应，不引用历史、不假设用户的个人事实，不提及核对过程。
尽量回应用户提出的问题或情绪；不确定时坦诚说明。用简短中文回答。"""


def local_datetime(value):
    """Parse stored ISO timestamp; naive legacy timestamps have no reliable timezone."""
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone(LOCAL_TZ) if parsed.tzinfo else None
    except (TypeError, ValueError, OverflowError):
        return None


def describe_memory_time(value, now):
    recorded = local_datetime(value)
    if recorded is None or recorded > now:
        return {"记录日期": None, "时间说明": "记录时间不可确认"}
    days = (now.date() - recorded.date()).days
    weekday = "一二三四五六日"[recorded.weekday()]
    return {"记录日期": recorded.date().isoformat(), "星期": "周" + weekday,
            "距今天的日历天数": days,
            "时间说明": "以上是对话记录时间，并不一定是事情发生时间"}


def correct_week_reference(reply, today):
    """Drop an incorrect relative-week qualifier when an explicit date proves it wrong."""
    dates = re.findall(r"(?<!\d)(\d{1,2})月(\d{1,2})日", reply)
    if len(dates) != 1:
        return reply
    month, day = map(int, dates[0])
    try:
        stated_date = today.replace(month=month, day=day)
    except ValueError:
        return reply
    if abs((today - stated_date).days) > 180:
        return reply
    monday = today - timedelta(days=today.weekday())
    if monday <= stated_date < monday + timedelta(days=7):
        weekday = "一二三四五六日"[stated_date.weekday()]
        return re.sub(rf"上周{weekday}", "周" + weekday, reply)
    return reply


class ModelError(Exception):
    pass


def next_memory_id(db):
    row = db.execute("SELECT value FROM settings WHERE key='next_memory_id'").fetchone()
    next_id = int(row["value"]) if row else 1
    next_id = max(next_id, db.execute("SELECT COALESCE(MAX(id), 0) FROM memories").fetchone()[0] + 1)
    db.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('next_memory_id', ?)", (str(next_id + 1),))
    return next_id


def confirmation_answer(text):
    """Only unambiguous short answers apply to a pending question."""
    compact = re.sub(r"[\s，。！!、,.？?]+", "", text)
    if compact in {"是", "是的", "对", "对的", "没错", "是这样", "确实是", "确认"}:
        return "confirmed"
    if compact in {"不是", "不是的", "不对", "不", "没有", "并不是", "否", "不确认"}:
        return "rejected"
    return None


def has_explicit_profile_scope(evidence):
    """Conservatively distinguish durable self-description from a single event."""
    durable = ("平时", "通常", "总是", "经常", "每次", "每天", "每周", "一直", "一贯", "长期", "以后", "习惯", "我觉得自己", "我认为自己", "我的性格", "我比较", "我喜欢", "我不喜欢", "我讨厌", "我偏爱")
    temporary = ("今天", "这次", "现在", "刚才", "今晚", "此刻")
    recurring = ("平时", "通常", "总是", "经常", "每次", "每天", "每周", "一直", "一贯", "长期", "以后", "习惯")
    if any(marker in evidence for marker in temporary) and not any(marker in evidence for marker in recurring):
        return False
    return any(marker in evidence for marker in durable)


class OpenAICompatibleModel:
    def __init__(self, base_url, api_key, model):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model

    def complete(self, messages, json_output=False):
        system_text = messages[0]["content"]
        stage = next((name for needle, name in (("记忆检索器", "select"), ("事实核对器", "verify"),
                     ("核对复审员", "review"), ("修正陪伴机器人", "repair"),
                     ("值得未来陪伴", "extract"), ("观察候选提取器", "infer")) if needle in system_text), "generate")
        return timed_call("model_" + stage, self._complete, messages, json_output)

    def _complete(self, messages, json_output=False):
        body = {"model": self.model, "messages": messages, "temperature": 0.3}
        if "dashscope.aliyuncs.com" in self.url or ".maas.aliyuncs.com" in self.url:
            body["enable_thinking"] = False
        if json_output:
            body["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            self.url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                result = json.load(response)
            content = result["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty model response")
            return content
        except urllib.error.HTTPError as exc:
            # Keep only bounded provider error codes, never request headers or body.
            code = None
            try:
                data = json.loads(exc.read(4096))
                value = data.get("error", {}).get("code")
                if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", value):
                    code = value
            except (ValueError, TypeError, AttributeError, OSError):
                pass
            suffix = f", {code}" if code else ""
            raise ModelError(f"模型服务请求失败（HTTP {exc.code}{suffix}）") from exc
        except (OSError, urllib.error.URLError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ModelError("模型服务调用失败") from exc


class CompanionService:
    def __init__(self, db_path, model, clock=None, parallel_extraction=None, embedder=None, parallel_observation=None):
        self.db_path = str(db_path)
        self.model = model
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.parallel_extraction = (os.environ.get("COMPANION_PARALLEL_EXTRACT", "1") != "0"
                                    if parallel_extraction is None else parallel_extraction)
        self.parallel_observation = (os.environ.get("COMPANION_PARALLEL_OBSERVATION", "0") == "1"
                                     if parallel_observation is None else parallel_observation)
        self.lock = threading.Lock()
        self.semantic = SemanticMemory(self.db_path, embedder) if embedder is not None else None
        self._semantic_schedule_lock = threading.Lock()
        self._semantic_future = None
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS turns (
                    message_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                    user_text TEXT NOT NULL, reply TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY, summary TEXT NOT NULL, kind TEXT NOT NULL,
                    status TEXT NOT NULL, source_text TEXT NOT NULL,
                    source_message_id TEXT NOT NULL, created_at TEXT NOT NULL,
                    FOREIGN KEY(source_message_id) REFERENCES turns(message_id)
                );
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS memory_versions (
                    id INTEGER PRIMARY KEY, memory_id INTEGER NOT NULL, summary TEXT NOT NULL,
                    kind TEXT NOT NULL, status TEXT NOT NULL, source_text TEXT NOT NULL,
                    changed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_origins (
                    memory_id INTEGER NOT NULL, message_id TEXT NOT NULL,
                    PRIMARY KEY(memory_id, message_id)
                );
                CREATE TABLE IF NOT EXISTS turn_memory_refs (
                    message_id TEXT NOT NULL, memory_id INTEGER NOT NULL,
                    PRIMARY KEY(message_id, memory_id)
                );
                CREATE TABLE IF NOT EXISTS redacted_turns (
                    message_id TEXT PRIMARY KEY, request_hash TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS profile_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, summary TEXT NOT NULL,
                    state TEXT NOT NULL, created_at TEXT NOT NULL, creation_message_id TEXT NOT NULL,
                    last_asked_at TEXT, confirmed_memory_id INTEGER
                );
                CREATE TABLE IF NOT EXISTS candidate_sources (
                    candidate_id INTEGER NOT NULL, memory_id INTEGER NOT NULL,
                    message_id TEXT NOT NULL, quote TEXT NOT NULL,
                    PRIMARY KEY(candidate_id, memory_id, message_id)
                );
                CREATE TABLE IF NOT EXISTS pending_confirmations (
                    session_id TEXT PRIMARY KEY, candidate_id INTEGER NOT NULL,
                    question_message_id TEXT NOT NULL, asked_at TEXT NOT NULL
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(memories)")}
            if "version" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
            if "updated_at" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN updated_at TEXT")
            if "layer" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN layer TEXT NOT NULL DEFAULT 'experience'")
                db.execute("UPDATE memories SET layer='profile' WHERE kind IN ('preference', 'habit', 'personality', 'interaction_preference')")
            if "basis" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN basis TEXT NOT NULL DEFAULT 'legacy_unverified'")
            if "evidence" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN evidence TEXT")
            db.execute("INSERT OR IGNORE INTO memory_origins SELECT id, source_message_id FROM memories")
            db.execute("""INSERT OR IGNORE INTO memory_origins (memory_id, message_id)
                SELECT v.memory_id, t.message_id FROM memory_versions v JOIN turns t
                ON t.user_text=v.source_text JOIN memories m ON m.id=v.memory_id""")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS memory_vectors (
                    memory_id INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
                    memory_version INTEGER NOT NULL, model TEXT NOT NULL,
                    dimensions INTEGER NOT NULL, vector BLOB NOT NULL, indexed_at TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS memory_vector_invalidate
                AFTER UPDATE OF version,summary,status,source_text ON memories
                WHEN OLD.version != NEW.version OR OLD.summary != NEW.summary
                  OR OLD.status != NEW.status OR OLD.source_text != NEW.source_text
                BEGIN DELETE FROM memory_vectors WHERE memory_id=NEW.id; END;
            """)
        if self.semantic:
            self.schedule_semantic_index()

    def schedule_semantic_index(self):
        if not self.semantic:
            return None
        with self._semantic_schedule_lock:
            if self._semantic_future is None or self._semantic_future.done():
                self._semantic_future = SEMANTIC_INDEX_POOL.submit(self.semantic.backfill)
            return self._semantic_future

    def semantic_status(self):
        if not self.semantic:
            return {"enabled": False}
        with self.connect() as db:
            total = db.execute("SELECT COUNT(*) FROM memories WHERE source_text<>'[关联原话已删除]'").fetchone()[0]
            indexed = db.execute("""SELECT COUNT(*) FROM memory_vectors v JOIN memories m
                ON m.id=v.memory_id AND m.version=v.memory_version WHERE v.model=? AND v.dimensions=?
                AND m.source_text<>'[关联原话已删除]'""",(self.semantic.embedder.model,self.semantic.embedder.dimensions)).fetchone()[0]
        future = self._semantic_future
        error = None
        if future and future.done():
            try:
                exc = future.exception()
                error = type(exc).__name__ if exc else None
            except Exception:
                error = "cancelled"
        return {"enabled":True,"model":self.semantic.embedder.model,"dimensions":self.semantic.embedder.dimensions,
                "indexed":indexed,"pending":total-indexed,"indexing":bool(future and not future.done()),"last_error_type":error}

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=300)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA secure_delete=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def chat(self, session_id, message_id, user_text):
        result = self._chat(session_id, message_id, user_text)
        self.schedule_semantic_index()
        return result

    def _chat(self, session_id, message_id, user_text):
        # Serialize turns so retries and concurrent requests cannot duplicate memories.
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM turns WHERE message_id=?", (message_id,)).fetchone()
            if existing:
                redacted = db.execute("SELECT request_hash FROM redacted_turns WHERE message_id=?", (message_id,)).fetchone()
                if redacted:
                    digest = hashlib.sha256((session_id + "\0" + user_text).encode("utf-8")).hexdigest()
                    if digest != redacted["request_hash"]:
                        raise ValueError("message_id 已被其他请求使用")
                    return {"message_id": message_id, "reply": "关联内容已删除。"}
                if existing["session_id"] != session_id or existing["user_text"] != user_text:
                    raise ValueError("message_id 已被其他请求使用")
                return {"message_id": message_id, "reply": existing["reply"]}
            instant = self.clock()
            if instant.tzinfo is None or instant.utcoffset() is None:
                raise ValueError("clock must return a timezone-aware datetime")
            pending = db.execute("""SELECT p.*, c.summary, c.kind, c.state FROM pending_confirmations p
                JOIN profile_candidates c ON c.id=p.candidate_id WHERE p.session_id=?""", (session_id,)).fetchone()
            if pending:
                asked_at = local_datetime(pending["asked_at"])
                valid = asked_at is not None and timedelta(0) <= instant.astimezone(LOCAL_TZ) - asked_at <= CONFIRMATION_TIMEOUT
                answer = confirmation_answer(user_text) if valid and pending["state"] == "asked" else None
                db.execute("DELETE FROM pending_confirmations WHERE session_id=?", (session_id,))
                if answer:
                    now = instant.astimezone(timezone.utc).isoformat()
                    sources = db.execute("""SELECT s.* FROM candidate_sources s JOIN memories m ON m.id=s.memory_id
                        JOIN turns t ON t.message_id=s.message_id WHERE s.candidate_id=?
                        AND s.message_id NOT IN (SELECT message_id FROM redacted_turns)""", (pending["candidate_id"],)).fetchall()
                    if answer == "confirmed" and len({row["message_id"] for row in sources}) < 2:
                        answer = "invalid"
                    reply = {"confirmed": "明白，我会记住你的确认。", "rejected": "明白，我不会把这当成你的习惯或性格。", "invalid": "之前的依据已经变化，我暂时不会保存这条观察。"}[answer]
                    db.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?)", (message_id, session_id, user_text, reply, now))
                    memory_id = None
                    if answer == "confirmed":
                        memory_id = next_memory_id(db)
                        db.execute("""INSERT INTO memories (id,summary,kind,status,source_text,source_message_id,created_at,layer,basis,evidence)
                            VALUES (?,?,?,?,?,?,?,'profile','user_confirmed',?)""",
                            (memory_id, pending["summary"], pending["kind"], "用户确认", user_text, message_id, now, user_text))
                        for source in sources:
                            db.execute("INSERT OR IGNORE INTO memory_origins VALUES (?, ?)", (memory_id, source["message_id"]))
                        for origin in (message_id, pending["question_message_id"]):
                            db.execute("INSERT OR IGNORE INTO memory_origins VALUES (?, ?)", (memory_id, origin))
                        db.execute("INSERT OR IGNORE INTO turn_memory_refs VALUES (?, ?)", (message_id, memory_id))
                    db.execute("UPDATE profile_candidates SET state=?, confirmed_memory_id=? WHERE id=?", (answer, memory_id, pending["candidate_id"]))
                    return {"message_id": message_id, "reply": reply}
                db.execute("UPDATE profile_candidates SET state='deferred' WHERE id=? AND state='asked'", (pending["candidate_id"],))
            forget = re.fullmatch(r"(?:请)?忘记记忆\s*(\d+)[。！!]?", user_text.strip())
            if forget:
                memory_id = int(forget.group(1))
                row = db.execute("SELECT version FROM memories WHERE id=?", (memory_id,)).fetchone()
                if row is None:
                    reply = "没有找到这条记忆。"
                else:
                    self._change_memory(db, memory_id, row["version"])
                    reply = "这条记忆已从长期记忆中删除。"
                now = self.clock().astimezone(timezone.utc).isoformat()
                db.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?)", (message_id, session_id, user_text, reply, now))
                return {"message_id": message_id, "reply": reply}
            if re.match(r"^(?:请)?(?:忘记|删除|清除|抹掉|别再记得)(?:关于|有关|我(?:说过|之前)|那(?:段|条)|这(?:段|条)|记忆|回忆)", user_text.strip()):
                reply = "请先在记忆列表中确认编号，再说忘记记忆加上编号。"
                now = self.clock().astimezone(timezone.utc).isoformat()
                db.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?)", (message_id, session_id, user_text, reply, now))
                return {"message_id": message_id, "reply": reply}
            cutoff = db.execute("SELECT value FROM settings WHERE key='history_cutoff'").fetchone()
            cutoff_id = int(cutoff["value"]) if cutoff else 0
            history = db.execute(
                "SELECT message_id, user_text, reply FROM turns WHERE session_id=? AND rowid>? AND message_id NOT IN (SELECT message_id FROM redacted_turns) ORDER BY rowid DESC LIMIT 6",
                (session_id, cutoff_id),
            ).fetchall()
            columns = "id, summary, kind, status, created_at, updated_at, version, layer, basis, evidence"
            profiles = db.execute(f"SELECT {columns} FROM memories WHERE layer='profile' AND source_text<>'[关联原话已删除]' ORDER BY id DESC LIMIT 50").fetchall()
            experiences = db.execute(f"SELECT {columns} FROM memories WHERE layer!='profile' AND source_text<>'[关联原话已删除]' ORDER BY id DESC LIMIT 100").fetchall()
            recent = [*profiles, *experiences]
            recent_ids = {row["id"] for row in recent}
            terms = old_memory_terms(user_text)
            has_older = bool(terms or self.semantic) and db.execute("SELECT COUNT(*) FROM memories WHERE source_text<>'[关联原话已删除]'").fetchone()[0] > len(recent)
            semantic_query = None
            indexed = (self.semantic and has_older and db.execute("""SELECT 1 FROM memory_vectors v
                JOIN memories m ON m.id=v.memory_id AND m.version=v.memory_version
                WHERE v.model=? AND v.dimensions=? AND m.source_text<>'[关联原话已删除]' LIMIT 1""",
                (self.semantic.embedder.model,self.semantic.embedder.dimensions)).fetchone())
            if indexed:
                semantic_query = SEMANTIC_QUERY_POOL.submit(self.semantic.embedder.embed, [user_text])
            older_hits = []
            if terms and has_older:
                where = " OR ".join("(summary LIKE ? OR COALESCE(evidence,'') LIKE ?)" for _ in terms)
                params = [value for term in terms for value in ("%" + term + "%", "%" + term + "%")]
                candidates = db.execute(f"SELECT {columns} FROM memories WHERE source_text<>'[关联原话已删除]' AND ({where}) ORDER BY id DESC LIMIT 500", params).fetchall()
                candidates = [row for row in candidates if row["id"] not in recent_ids]
                candidates.sort(key=lambda row: (sum(len(term) for term in terms if term.lower() in (row["summary"] + " " + (row["evidence"] or "")).lower()), row["id"]), reverse=True)
                older_hits = candidates[:30]
            if semantic_query:
                try:
                    query_vector = semantic_query.result(timeout=2.5)[0]
                    exclude = recent_ids | {row["id"] for row in older_hits}
                    semantic_ids = self.semantic.search(db, query_vector, excluded_ids=exclude, limit=30)
                    if semantic_ids:
                        placeholders = ",".join("?" for _ in semantic_ids)
                        older_hits.extend(db.execute(f"SELECT {columns} FROM memories WHERE id IN ({placeholders})", semantic_ids).fetchall())
                except Exception as exc:
                    # Retrieval is optional: lexical/recent retrieval remains available.
                    if os.environ.get("COMPANION_TIMING") == "1":
                        print(f"TIMING semantic_query_error={type(exc).__name__}", flush=True)
            memories = sorted([*recent, *older_hits], key=lambda row: row["id"], reverse=True)
            local_now = instant.astimezone(LOCAL_TZ)
            current_date = local_now.date().isoformat()
            weekday = "一二三四五六日"[local_now.weekday()]
            memory_context = []
            layers = {"长期了解": [], "近期近况": [], "较早经历": []}
            for row in reversed(memories):
                item = dict(row)
                created = item.pop("created_at")
                item["记录时间信息"] = describe_memory_time(created, local_now)
                updated = item.pop("updated_at")
                if updated:
                    item["更新日期信息"] = describe_memory_time(updated, local_now)
                memory_context.append(item)
                last_seen = local_datetime(updated or created)
                if item["layer"] == "profile":
                    layers["长期了解"].append(item)
                elif last_seen and timedelta(0) <= local_now - last_seen <= timedelta(days=RECENT_DAYS):
                    layers["近期近况"].append(item)
                else:
                    layers["较早经历"].append(item)
            for outstanding in db.execute("SELECT * FROM pending_confirmations").fetchall():
                outstanding_at = local_datetime(outstanding["asked_at"])
                if outstanding_at is None or not timedelta(0) <= local_now - outstanding_at <= CONFIRMATION_TIMEOUT:
                    db.execute("UPDATE profile_candidates SET state='deferred' WHERE id=? AND state='asked'", (outstanding["candidate_id"],))
                    db.execute("DELETE FROM pending_confirmations WHERE session_id=?", (outstanding["session_id"],))
            last_question = db.execute("SELECT MAX(last_asked_at) FROM profile_candidates").fetchone()[0]
            last_question_at = local_datetime(last_question) if last_question else None
            allow_question = (not db.execute("SELECT 1 FROM pending_confirmations LIMIT 1").fetchone()
                              and (last_question_at is None or local_now - last_question_at >= CONFIRMATION_COOLDOWN))
            available_observations = []
            if allow_question:
                for candidate in db.execute("SELECT id, kind, summary, last_asked_at FROM profile_candidates WHERE state IN ('ready','deferred') ORDER BY id DESC LIMIT 20"):
                    last_asked = local_datetime(candidate["last_asked_at"]) if candidate["last_asked_at"] else None
                    if last_asked and local_now - last_asked < timedelta(days=7):
                        continue
                    available_observations.append({"id": candidate["id"], "kind": candidate["kind"], "summary": candidate["summary"]})
            # First select individual evidence records; preserve their identities and provenance.
            ask_candidate = None
            if memory_context:
                try:
                    selection = json.loads(self.model.complete([
                        {"role": "system", "content": SELECT},
                        {"role": "user", "content": json.dumps({"当前话语": user_text, "本次对话": [dict(row) for row in reversed(history)], "待确认观察": available_observations, **layers}, ensure_ascii=False)},
                    ], json_output=True))
                    selected = selection["ids"]
                    if not isinstance(selected, list) or any(type(value) is not int for value in selected):
                        raise ValueError("invalid selected IDs")
                    allowed = set(selected[:6])
                    # A user challenging a remembered quote needs relevant source
                    # evidence even if semantic selection omitted it. The anchor is
                    # only a retrieval hint; it never proves the entire claim.
                    if re.search(r"不记得|没印象|记不清|(?:说|提)过.*(?:吗|么|[?？])", user_text):
                        for item in reversed(memory_context):
                            if len(allowed) >= 6:
                                break
                            if has_event_anchor(user_text, [item.get("summary", ""), item.get("evidence") or ""]):
                                allowed.add(item["id"])
                    memory_context = [item for item in memory_context if item["id"] in allowed]
                    requested = selection.get("ask_candidate_id")
                    if type(requested) is int:
                        ask_candidate = next((item for item in available_observations if item["id"] == requested), None)
                except (ModelError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    raise ModelError("记忆检索失败，请重试") from exc
            if any(phrase in user_text for phrase in ("不想说话", "不想聊", "不想回答", "别问", "不要问", "不用问", "先听我说", "只想倾诉", "只想你听", "只想让你听", "别给建议", "不要建议", "不想建议")) or any(mark in user_text for mark in ("?", "？")):
                ask_candidate = None
            # Resolve historical evidence after selection so deleted/redacted turns
            # never enter model context and unrelated raw conversation stays private.
            for item in memory_context:
                # An explicit user edit replaces the previous description; old
                # origins remain for deletion bookkeeping, not as current evidence.
                if item["basis"] == "user_edited":
                    item["来源原话"] = []
                    continue
                sources = db.execute("""SELECT t.user_text, t.created_at FROM memory_origins o
                    JOIN turns t ON t.message_id=o.message_id
                    LEFT JOIN redacted_turns r ON r.message_id=t.message_id
                    WHERE o.memory_id=? AND r.message_id IS NULL
                    ORDER BY t.created_at, t.rowid""", (item["id"],)).fetchall()
                distinct = []
                for source in sources:
                    quote = source["user_text"]
                    if quote and quote != "[关联内容已删除]" and not any(x["原话"] == quote for x in distinct):
                        distinct.append({"原话": quote, "记录时间信息": describe_memory_time(source["created_at"], local_now)})
                item["来源原话"] = distinct[:3] + (distinct[-1:] if len(distinct) > 3 else [])
            selected_layers = {name: [item for item in items if item in memory_context] for name, items in layers.items()}
            messages = [{"role": "system", "content": SYSTEM}, {
                "role": "system", "content": f"当前北京时间日期：{current_date}，周{weekday}。\n"
                "以下是分层记忆，按记录时间从旧到新排列，可能过时或未经确认：\n" +
                json.dumps(selected_layers, ensure_ascii=False),
            }]
            if ask_candidate:
                messages.append({"role": "system", "content": "本轮可能在回复末尾追加一个用户画像确认问题。请先接住用户的当前话语，回复中不要另提问题。"})
            for row in reversed(history):
                messages.extend([{"role": "user", "content": row["user_text"]},
                                 {"role": "assistant", "content": row["reply"]}])
            messages.append({"role": "user", "content": user_text})
            # Freeze the exact same evidence used by the serial pipeline. The worker
            # performs only a model call; SQLite stays on this thread and all writes
            # remain inside the transaction after extraction and verification succeed.
            prior_sources = []
            for selected_memory in memory_context:
                row = db.execute("SELECT id, layer, source_text FROM memories WHERE id=?", (selected_memory["id"],)).fetchone()
                if row and row["layer"] == "experience" and row["source_text"] != "[关联原话已删除]":
                    prior_sources.append({"id": row["id"], "source_text": row["source_text"]})
            existing_observations = [dict(row) for row in db.execute("SELECT kind, summary, state FROM profile_candidates ORDER BY id DESC LIMIT 30")]
            extraction_messages = [
                {"role": "system", "content": EXTRACT + f"\n当前北京时间日期：{current_date}，周{weekday}。"},
                {"role": "user", "content": json.dumps({"用户原话": user_text, "相关已有记忆": memory_context, "既有经历原话": prior_sources,
                    "已有观察": existing_observations}, ensure_ascii=False)},
            ]
            extraction_future = (EXTRACTION_POOL.submit(self.model.complete, extraction_messages, json_output=True)
                                 if self.parallel_extraction else None)
            inference_scheduled = None
            if self.parallel_observation and extraction_future is not None and prior_sources and not ask_candidate:
                # Schedule as soon as extraction finishes, even if that occurs while
                # reply generation or verification is running. The callback never
                # touches SQLite, and failed speculative work remains optional.
                inference_scheduled = Future()
                def schedule_inference(completed):
                    next_future = None
                    try:
                        preview = json.loads(completed.result())
                        items = preview.get("memories", []) if isinstance(preview, dict) else []
                        if (isinstance(preview, dict) and isinstance(items, list) and not preview.get("observations")
                                and any(isinstance(item, dict) and item.get("kind") not in PROFILE_KINDS
                                        and all(isinstance(item.get(k), str) and item[k].strip() for k in ("summary", "kind", "status"))
                                        for item in items[:5])):
                            inference_messages = [
                                {"role": "system", "content": INFER},
                                {"role": "user", "content": json.dumps({"当前用户原话": user_text, "过去不同交流的原话": prior_sources,
                                    "已有观察": existing_observations}, ensure_ascii=False)},
                            ]
                            next_future = EXTRACTION_POOL.submit(self.model.complete, inference_messages, json_output=True)
                    except Exception:
                        pass
                    inference_scheduled.set_result(next_future)
                extraction_future.add_done_callback(schedule_inference)
            reply = self.model.complete(messages).strip()
            reply = correct_week_reference(reply, local_now.date())
            question = None
            try:
                user_context = user_text + "\n" + "\n".join(row["user_text"] for row in history)
                def apply_literal_guards(verdict, candidate):
                    if "不想动" not in user_context and asserts_unmentioned_state(candidate, "不想动"):
                        return {"ok": False, "issues": ["用户没有说不想动，不能推断这一状态"]}
                    for phrase in ("不想走动", "不想活动", "不想运动"):
                        if phrase not in user_context and asserts_unmentioned_state(candidate, phrase):
                            return {"ok": False, "issues": ["用户没有说" + phrase + "，不能推断这一状态"]}
                    if "在家" not in user_context and asserts_current_home(candidate):
                        return {"ok": False, "issues": ["用户没有说明在家，不能断言当前位置"]}
                    if (re.search(r"不记得|没印象|记不清", user_text)
                            and re.search(r"(?:随口|顺口)(?:一说|一提|说说|提到)", candidate)
                            and not re.search(r"(?:随口|顺口)(?:一说|一提|说说|提到)", user_context)):
                        return {"ok": False, "issues": ["不能猜测用户当时只是随口一提"]}
                    if (re.search(r"不记得|没印象|记不清", user_text)
                            and re.search(r"(?:我|是我).{0,6}记错|你(?:没|没有)提过|你(?:没|没有)说过", candidate)
                            and any(has_event_anchor(user_text, [s["原话"] for s in item.get("来源原话", [])])
                                    for item in memory_context)):
                        return {"ok": False, "issues": ["存在相关原话，不能只因为用户没印象就断言用户没说过或自己记错；核对原话后回应"]}
                    if (re.search(r"(?:你|所以|看来)[^。！？\n]{0,12}(?:还没有|还没|没有|没)(?:买到|购买|买|入手)", candidate)
                            and not re.search(r"没买|没有买|未买|没购买|未购买|没入手", user_context)):
                        return {"ok": False, "issues": ["没有购买记录不代表用户现在没有购买"]}
                    if (re.search(r"自杀|自残|伤害自己|轻生", user_text)
                            and re.search(r"(?<!\d)(?:400|800)[-\s]?\d{3,4}[-\s]?\d{3,4}(?!\d)|(?<!\d)0\d{2,3}[-\s]?\d{7,8}(?!\d)", candidate)):
                        return {"ok": False, "issues": ["删除未经核实的具体热线，建议联系当地紧急服务和可信赖的人"]}
                    return verdict
                def review_rejection(verdict, candidate):
                    if not isinstance(verdict, dict) or verdict.get("ok") is not False or not verdict.get("issues"):
                        return verdict
                    try:
                        second = json.loads(self.model.complete([
                            {"role": "system", "content": CHALLENGE},
                            {"role": "user", "content": json.dumps({"当前话语": user_text, "近期对话": [dict(row) for row in reversed(history)], "当前日期": current_date, "记忆": memory_context, "候选回复": candidate, "原核对意见": verdict["issues"]}, ensure_ascii=False)},
                        ], json_output=True))
                        # Do not allow an uncertain location rejection to be overturned
                        # without an explicit location in the user's current utterance.
                        location_risk = "在家" not in user_text and asserts_current_home(candidate)
                        motion_risk = "不想动" not in user_text and asserts_unmentioned_state(candidate, "不想动")
                        if isinstance(second, dict) and type(second.get("ok")) is bool and not (second["ok"] and (location_risk or motion_risk)):
                            return second
                    except (ModelError, ValueError, TypeError, json.JSONDecodeError):
                        pass
                    return verdict
                verdict = json.loads(self.model.complete([
                    {"role": "system", "content": VERIFY},
                    {"role": "user", "content": json.dumps({"当前话语": user_text, "近期对话": [dict(row) for row in reversed(history)], "当前日期": current_date, "记忆": memory_context, "候选回复": reply}, ensure_ascii=False)},
                ], json_output=True))
                if not isinstance(verdict, dict) or type(verdict.get("ok")) is not bool:
                    verdict = {"ok": False, "issues": ["无法确认回复中的事实是否有依据"]}
                else:
                    verdict = review_rejection(verdict, reply)
                verdict = apply_literal_guards(verdict, reply)
                if not verdict["ok"]:
                    reply = self.model.complete([
                        {"role": "system", "content": REPAIR},
                        {"role": "user", "content": json.dumps({"当前话语": user_text, "近期对话": [dict(row) for row in reversed(history)], "当前日期": current_date, "记忆": memory_context, "候选回复": reply, "问题": verdict.get("issues", [])}, ensure_ascii=False)},
                    ]).strip()
                    reply = correct_week_reference(reply, local_now.date())
                    recheck = json.loads(self.model.complete([
                        {"role": "system", "content": VERIFY},
                        {"role": "user", "content": json.dumps({"当前话语": user_text, "近期对话": [dict(row) for row in reversed(history)], "当前日期": current_date, "记忆": memory_context, "候选回复": reply}, ensure_ascii=False)},
                    ], json_output=True))
                    recheck = review_rejection(recheck, reply)
                    recheck = apply_literal_guards(recheck, reply)
                    if not isinstance(recheck, dict) or recheck.get("ok") is not True:
                        reply = self.model.complete([
                            {"role": "system", "content": SAFE_RESPONSE},
                            {"role": "user", "content": user_text},
                        ]).strip()
                        final_check = json.loads(self.model.complete([
                            {"role": "system", "content": VERIFY},
                            {"role": "user", "content": json.dumps({"当前话语": user_text, "近期对话": [], "当前日期": current_date, "记忆": [], "候选回复": reply}, ensure_ascii=False)},
                        ], json_output=True))
                        final_check = apply_literal_guards(final_check, reply)
                        if not isinstance(final_check, dict) or final_check.get("ok") is not True:
                            reply = safe_fallback(user_text)
            except (ModelError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ModelError("回复核对失败，请重试") from exc
            if ask_candidate and any(mark in reply for mark in ("?", "？")):
                # Keep an independently complete statement, but never leave two questions
                # whose short answer could be attributed to the wrong one.
                without_final_question = re.sub(r"[^。！？!?\n]*[？?]\s*$", "", reply).strip()
                if without_final_question and not any(mark in without_final_question for mark in ("?", "？")):
                    reply = without_final_question
            if ask_candidate and not any(mark in reply for mark in ("?", "？")):
                prefix = "你" + ask_candidate["summary"].removeprefix("用户").removeprefix("你")
                question = f"我留意到{prefix}，平时也经常这样吗？"
                reply += "\n\n" + question
            try:
                extracted = json.loads(extraction_future.result() if extraction_future is not None
                                       else self.model.complete(extraction_messages, json_output=True))
                candidates = extracted["memories"]
                updates = extracted.get("updates", [])
                observations = extracted.get("observations", [])
                if not isinstance(candidates, list) or not isinstance(updates, list) or not isinstance(observations, list):
                    raise ValueError("invalid memories")
            except (ModelError, ValueError, KeyError, TypeError) as exc:
                # Do not persist a completed turn without its extraction result.
                raise ModelError("记忆提取失败，请重试") from exc
            now = instant.astimezone(timezone.utc).isoformat()
            db.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?)",
                       (message_id, session_id, user_text, reply, now))
            if question and question in reply:
                db.execute("UPDATE profile_candidates SET state='asked', last_asked_at=? WHERE id=?", (now, ask_candidate["id"]))
                db.execute("INSERT OR REPLACE INTO pending_confirmations VALUES (?, ?, ?, ?)", (session_id, ask_candidate["id"], message_id, now))
            dependency_ids = {item["id"] for item in memory_context}
            if question and question in reply:
                dependency_ids.update(row[0] for row in db.execute("SELECT memory_id FROM candidate_sources WHERE candidate_id=?", (ask_candidate["id"],)))
            for previous in history:
                dependency_ids.update(row[0] for row in db.execute(
                    "SELECT memory_id FROM turn_memory_refs WHERE message_id=?", (previous["message_id"],)))
            for dependency_id in dependency_ids:
                db.execute("INSERT OR IGNORE INTO turn_memory_refs VALUES (?, ?)", (message_id, dependency_id))
            eligible = {item["id"] for item in memory_context}
            for update in updates[:5]:
                if not isinstance(update, dict):
                    continue
                memory_id = update.get("id")
                evidence, summary, status = (update.get(key) for key in ("evidence", "summary", "status"))
                if type(memory_id) is not int or memory_id not in eligible:
                    continue
                if not all(isinstance(value, str) and value.strip() for value in (evidence, summary, status)):
                    continue
                if evidence not in user_text:
                    continue
                row = db.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
                if row is None:
                    continue
                selected_item = next((item for item in memory_context if item["id"] == memory_id), None)
                sources = [s["原话"] for s in selected_item.get("来源原话", [])] if selected_item else []
                if not has_event_anchor(user_text, sources):
                    continue
                db.execute("INSERT INTO memory_versions (memory_id, summary, kind, status, source_text, changed_at) VALUES (?, ?, ?, ?, ?, ?)",
                           (memory_id, row["summary"], row["kind"], row["status"], row["source_text"], now))
                db.execute("UPDATE memories SET summary=?, status=?, source_text=?, source_message_id=?, updated_at=?, evidence=?, basis='model_extracted', version=version+1 WHERE id=?",
                           (summary[:500], status[:100], user_text, message_id, now, evidence, memory_id))
                db.execute("INSERT OR IGNORE INTO memory_origins VALUES (?, ?)", (memory_id, message_id))
            new_experiences = []
            for item in candidates[:5]:
                if not isinstance(item, dict):
                    continue
                summary, kind, status = item.get("summary"), item.get("kind"), item.get("status")
                if not all(isinstance(value, str) and value.strip() for value in (summary, kind, status)):
                    continue
                evidence = item.get("evidence")
                supported = isinstance(evidence, str) and bool(evidence.strip()) and evidence in user_text
                if kind in PROFILE_KINDS and not supported:
                    continue
                if kind in PROFILE_KINDS and not has_explicit_profile_scope(evidence):
                    summary, kind, status = evidence, "experience", "用户当次表达"
                layer = "profile" if kind in PROFILE_KINDS and supported else "experience"
                basis = "model_extracted" if supported else "unverified"
                next_id = next_memory_id(db)
                db.execute("INSERT INTO memories (id, summary, kind, status, source_text, source_message_id, created_at, layer, basis, evidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (next_id, summary[:500], kind[:40], status[:100], user_text, message_id, now, layer, basis, evidence if supported else None))
                db.execute("INSERT INTO memory_origins VALUES (?, ?)", (next_id, message_id))
                if layer == "experience":
                    new_experiences.append(next_id)
            if not observations and new_experiences and prior_sources:
                try:
                    inference_future = inference_scheduled.result() if inference_scheduled is not None else None
                    inferred = json.loads(inference_future.result() if inference_future is not None else self.model.complete([
                        {"role": "system", "content": INFER},
                        {"role": "user", "content": json.dumps({"当前用户原话": user_text, "过去不同交流的原话": prior_sources,
                            "已有观察": [dict(row) for row in db.execute("SELECT kind, summary, state FROM profile_candidates ORDER BY id DESC LIMIT 30")]}, ensure_ascii=False)},
                    ], json_output=True))
                    if isinstance(inferred, dict) and isinstance(inferred.get("observations"), list):
                        observations = inferred["observations"]
                except (ModelError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                    # Observation inference is optional; the reply and direct memories remain usable.
                    observations = []
            for observation in observations[:1]:
                if not isinstance(observation, dict) or not new_experiences:
                    continue
                memory_id = observation.get("from_memory_id")
                kind, summary, prior_quote, current_quote = (observation.get(key) for key in ("kind", "summary", "prior_quote", "current_quote"))
                if (type(memory_id) is not int or memory_id not in eligible or kind not in ("habit", "personality")
                        or observation.get("subject") != "user"):
                    continue
                if not all(isinstance(value, str) and value.strip() for value in (summary, prior_quote, current_quote)):
                    continue
                summary = summary.strip().rstrip("。！？!? ")
                if len(summary) < 2 or len(summary) > 60 or len(prior_quote.strip()) < 2 or len(current_quote.strip()) < 2:
                    continue
                prior = db.execute("""SELECT m.*, t.session_id, t.created_at AS turn_time FROM memories m
                    JOIN turns t ON t.message_id=m.source_message_id WHERE m.id=?""", (memory_id,)).fetchone()
                if not prior or prior["layer"] != "experience" or prior_quote not in prior["source_text"] or current_quote not in user_text:
                    continue
                if not observation_time_supported(summary, prior["source_text"], user_text):
                    continue
                prior_time = local_datetime(prior["turn_time"])
                if prior_time is None or prior_time > local_now:
                    continue
                if prior["session_id"] == session_id and prior_time.date() == local_now.date():
                    continue
                if db.execute("SELECT 1 FROM profile_candidates WHERE kind=? AND summary=?", (kind, summary)).fetchone():
                    continue
                cursor = db.execute("INSERT INTO profile_candidates (kind,summary,state,created_at,creation_message_id) VALUES (?,?,'ready',?,?)", (kind, summary, now, message_id))
                candidate_id = cursor.lastrowid
                db.execute("INSERT INTO candidate_sources VALUES (?,?,?,?)", (candidate_id, memory_id, prior["source_message_id"], prior_quote))
                db.execute("INSERT INTO candidate_sources VALUES (?,?,?,?)", (candidate_id, new_experiences[0], message_id, current_quote))
            return {"message_id": message_id, "reply": reply}

    def list_memories(self):
        with self.lock, self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM memories ORDER BY id DESC")]

    def list_profile_candidates(self):
        with self.lock, self.connect() as db:
            result = []
            for row in db.execute("SELECT * FROM profile_candidates ORDER BY id DESC"):
                candidate = dict(row)
                candidate["sources"] = [dict(source) for source in db.execute(
                    "SELECT memory_id, message_id, quote FROM candidate_sources WHERE candidate_id=?", (candidate["id"],))]
                result.append(candidate)
            return result

    def change_memory(self, memory_id, expected_version, changes=None):
        """Explicit ID-based edits; clear retained conversational context on changes."""
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._change_memory(db, memory_id, expected_version, changes)

    def deletion_preview(self, memory_id):
        with self.lock, self.connect() as db:
            row = db.execute("SELECT id, version FROM memories WHERE id=?", (memory_id,)).fetchone()
            if row is None:
                raise LookupError("memory not found")
            related = db.execute("""SELECT DISTINCT m.id, m.version, m.summary FROM memories m
                JOIN memory_origins other ON other.memory_id=m.id
                WHERE m.id!=? AND other.message_id IN
                (SELECT message_id FROM memory_origins WHERE memory_id=?) ORDER BY m.id""",
                (memory_id, memory_id)).fetchall()
            derived = db.execute("""SELECT DISTINCT c.id, c.summary, c.state, c.confirmed_memory_id
                FROM profile_candidates c JOIN candidate_sources s ON s.candidate_id=c.id
                WHERE s.memory_id=? ORDER BY c.id""", (memory_id,)).fetchall()
            return {"id": memory_id, "version": row["version"],
                    "shared_source_memories": [dict(item) for item in related],
                    "dependent_candidates": [dict(item) for item in derived]}

    def delete_with_shared_sources(self, memory_id, expected_version):
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT version FROM memories WHERE id=?", (memory_id,)).fetchone()
            if row is None:
                raise LookupError("memory not found")
            if row["version"] != expected_version:
                raise ValueError("version conflict")
            targets = db.execute("""SELECT DISTINCT m.id, m.version FROM memories m
                JOIN memory_origins o ON o.memory_id=m.id WHERE o.message_id IN
                (SELECT message_id FROM memory_origins WHERE memory_id=?)""", (memory_id,)).fetchall()
            for target in targets:
                if db.execute("SELECT 1 FROM memories WHERE id=?", (target["id"],)).fetchone():
                    self._change_memory(db, target["id"], target["version"])
            return {"id": memory_id, "deleted": True, "deleted_ids": [target["id"] for target in targets]}

    def delete_all_data(self):
        """Remove all local conversation and memory rows, including provenance and versions."""
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            counts = {name: db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                      for name in ("memories", "turns")}
            for name in ("pending_confirmations", "candidate_sources", "profile_candidates", "memory_versions", "memory_origins", "turn_memory_refs", "redacted_turns", "memories", "turns"):
                db.execute(f"DELETE FROM {name}")
            db.execute("DELETE FROM settings WHERE key='history_cutoff'")
            return {"deleted": True, "counts": counts}

    def _discard_derived_candidates(self, db, memory_id, redact_derived):
        derived = db.execute("""SELECT DISTINCT c.id, c.confirmed_memory_id FROM profile_candidates c
            LEFT JOIN candidate_sources s ON s.candidate_id=c.id
            WHERE s.memory_id=? OR c.confirmed_memory_id=?""", (memory_id, memory_id)).fetchall()
        for candidate in derived:
            derived_id = candidate["confirmed_memory_id"]
            if derived_id and derived_id != memory_id:
                derived_row = db.execute("SELECT version FROM memories WHERE id=?", (derived_id,)).fetchone()
                if derived_row:
                    if redact_derived:
                        self._change_memory(db, derived_id, derived_row["version"])
                    else:
                        db.execute("DELETE FROM memory_versions WHERE memory_id=?", (derived_id,))
                        db.execute("DELETE FROM memory_origins WHERE memory_id=?", (derived_id,))
                        db.execute("DELETE FROM turn_memory_refs WHERE memory_id=?", (derived_id,))
                        db.execute("DELETE FROM memories WHERE id=?", (derived_id,))
            db.execute("DELETE FROM pending_confirmations WHERE candidate_id=?", (candidate["id"],))
            db.execute("DELETE FROM candidate_sources WHERE candidate_id=?", (candidate["id"],))
            db.execute("DELETE FROM profile_candidates WHERE id=?", (candidate["id"],))

    def _change_memory(self, db, memory_id, expected_version, changes=None):
        row = db.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None:
            raise LookupError("memory not found")
        if row["version"] != expected_version:
            raise ValueError("version conflict")
        now = self.clock().astimezone(timezone.utc).isoformat()
        self._discard_derived_candidates(db, memory_id, changes is None)
        if changes is None:
            related = {row[0] for row in db.execute("SELECT message_id FROM memory_origins WHERE memory_id=?", (memory_id,))}
            related.update(row[0] for row in db.execute("SELECT message_id FROM turn_memory_refs WHERE memory_id=?", (memory_id,)))
            related.add(row["source_message_id"])
            for message_id in related:
                turn = db.execute("SELECT session_id, user_text FROM turns WHERE message_id=?", (message_id,)).fetchone()
                if turn is None or db.execute("SELECT 1 FROM redacted_turns WHERE message_id=?", (message_id,)).fetchone():
                    continue
                digest = hashlib.sha256((turn["session_id"] + "\0" + turn["user_text"]).encode("utf-8")).hexdigest()
                db.execute("INSERT INTO redacted_turns VALUES (?, ?)", (message_id, digest))
                db.execute("UPDATE memories SET source_text='[关联原话已删除]', evidence=NULL, basis='unverified' WHERE source_text=?", (turn["user_text"],))
                db.execute("DELETE FROM memory_versions WHERE source_text=?", (turn["user_text"],))
                db.execute("UPDATE turns SET user_text='[关联内容已删除]', reply='[关联内容已删除]' WHERE message_id=?", (message_id,))
            db.execute("DELETE FROM memory_versions WHERE memory_id=?", (memory_id,))
            db.execute("DELETE FROM memory_origins WHERE memory_id=?", (memory_id,))
            db.execute("DELETE FROM turn_memory_refs WHERE memory_id=?", (memory_id,))
            db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        else:
            db.execute("INSERT INTO memory_versions (memory_id, summary, kind, status, source_text, changed_at) VALUES (?, ?, ?, ?, ?, ?)",
                       (memory_id, row["summary"], row["kind"], row["status"], row["source_text"], now))
            layer = "profile" if changes["kind"] in PROFILE_KINDS else "experience"
            db.execute("UPDATE memories SET summary=?, kind=?, status=?, source_text=?, updated_at=?, layer=?, basis='user_edited', evidence=NULL, version=version+1 WHERE id=?",
                       (changes["summary"], changes["kind"], changes["status"], changes["source_text"], now, layer, memory_id))
        # Existing turns remain in storage for idempotency but are excluded from future prompts.
        cutoff = db.execute("SELECT COALESCE(MAX(rowid), 0) FROM turns").fetchone()[0]
        db.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('history_cutoff', ?)", (str(cutoff),))
        return {"id": memory_id, "version": expected_version + 1, "deleted": changes is None}


def make_handler(service, token, speech=None, voice_collector=None, voiceprint_shadow=None, realtime_factory=None):
    class Handler(BaseHTTPRequestHandler):
        def trace_id(self):
            value = self.headers.get('X-Companion-Turn-ID', '')
            return value if re.fullmatch(r'[0-9a-f]{16}', value) else os.urandom(8).hex()

        def trace(self, turn, stage, outcome, started, **details):
            if os.environ.get('COMPANION_TIMING') == '1':
                line = json.dumps({'at': datetime.now(timezone.utc).isoformat(), 'turn': turn, 'stage': stage, 'outcome': outcome,
                      'elapsed_ms': round((time.perf_counter()-started)*1000), **details}, ensure_ascii=False)
                print('TRACE ' + line, flush=True)
                if TRACE_LOGGER is not None:
                    TRACE_LOGGER.info(line)

        def respond(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            return not token or self.headers.get("Authorization") == "Bearer " + token

        def reject_unauthorized(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if 0 < length <= 8192:
                    self.rfile.read(length)
            except ValueError:
                pass
            return self.respond(401, {"error": "unauthorized"})

        def read_json(self):
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 8192:
                raise ValueError("invalid body size")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("invalid body")
            return body

        def voice_control_allowed(self):
            if not self.authorized():
                self.reject_unauthorized()
                return False
            try:
                local = ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                local = False
            if not local:
                self.respond(403, {"error":"local_only"})
                return False
            if voice_collector is None:
                self.respond(503, {"error":"voice_capture_unavailable"})
                return False
            return True

        def do_GET(self):
            if self.path == "/api/voiceprint":
                if not self.voice_control_allowed(): return
                if voiceprint_shadow is None: return self.respond(503, {"error":"voiceprint_unavailable"})
                return self.respond(200, voiceprint_shadow.status())
            if self.path == "/api/voice-capture":
                if not self.voice_control_allowed(): return
                return self.respond(200, voice_collector.status())
            if self.path == "/api/semantic-status":
                if not self.authorized():
                    return self.reject_unauthorized()
                return self.respond(200, service.semantic_status())
            if self.path == "/api/profile-candidates":
                if not self.authorized():
                    return self.respond(401, {"error": "unauthorized"})
                return self.respond(200, {"candidates": service.list_profile_candidates()})
            preview = re.fullmatch(r"/api/memories/([1-9][0-9]*)/deletion-preview", self.path)
            if preview:
                if not self.authorized():
                    return self.respond(401, {"error": "unauthorized"})
                try:
                    return self.respond(200, service.deletion_preview(int(preview.group(1))))
                except LookupError:
                    return self.respond(404, {"error": "not_found"})
            if self.path != "/api/memories":
                return self.respond(404, {"error": "not_found"})
            if not self.authorized():
                return self.reject_unauthorized()
            return self.respond(200, {"memories": service.list_memories()})

        def memory_change(self, delete=False):
            match = re.fullmatch(r"/api/memories/([1-9][0-9]*)", self.path)
            if not match:
                return self.respond(404, {"error": "not_found"})
            if not self.authorized():
                return self.reject_unauthorized()
            try:
                body = self.read_json()
                version = body.get("version")
                if type(version) is not int or version < 1:
                    raise ValueError("invalid version")
                if delete and body.get("include_shared_source") is True:
                    return self.respond(200, service.delete_with_shared_sources(int(match.group(1)), version))
                changes = None
                if not delete:
                    fields = ("summary", "kind", "status", "source_text")
                    if not all(isinstance(body.get(k), str) and body[k].strip() and len(body[k]) <= 2000 for k in fields):
                        raise ValueError("invalid fields")
                    changes = {key: body[key] for key in fields}
                return self.respond(200, service.change_memory(int(match.group(1)), version, changes))
            except LookupError:
                return self.respond(404, {"error": "not_found"})
            except (ValueError, TypeError, json.JSONDecodeError):
                return self.respond(400, {"error": "invalid_request_or_version_conflict"})

        def do_PATCH(self):
            return self.memory_change()

        def do_DELETE(self):
            if self.path == "/api/voice-capture/samples":
                if not self.voice_control_allowed(): return
                try:
                    return self.respond(200, voice_collector.delete_all())
                except OSError:
                    return self.respond(500, {"error":"sample_delete_failed"})
            if self.path == "/api/data":
                if not self.authorized():
                    return self.reject_unauthorized()
                return self.respond(200, service.delete_all_data())
            return self.memory_change(delete=True)

        def do_POST(self):
            if self.path == '/api/asr-stream':
                if not self.authorized():
                    self.close_connection = True
                    return self.respond(401, {'error': 'unauthorized'})
                if realtime_factory is None:
                    self.close_connection = True
                    return self.respond(503, {'error': 'streaming_unavailable'})
                turn, started, stream, total = self.trace_id(), time.perf_counter(), None, 0
                retain_for_test = ((voice_collector is not None and voice_collector.status()['armed']) or
                                   (voiceprint_shadow is not None and voiceprint_shadow.status()['armed']))
                captured = bytearray() if retain_for_test else None
                try:
                    if self.headers.get('Transfer-Encoding', '').lower() != 'chunked' or self.headers.get('Content-Length') is not None:
                        raise ValueError('chunked encoding required')
                    self.connection.settimeout(20)
                    stream = realtime_factory()
                    chunks = 0
                    while True:
                        line = self.rfile.readline(128)
                        if not line.endswith(b'\r\n') or len(line) > 32:
                            raise ValueError('invalid chunk size')
                        if not re.fullmatch(rb'[0-9a-fA-F]+\r\n', line):
                            raise ValueError('invalid chunk size')
                        size = int(line[:-2], 16)
                        if size == 0:
                            if self.rfile.read(2) != b'\r\n': raise ValueError('invalid terminator')
                            break
                        chunks += 1
                        if chunks > 4096: raise ValueError('too many chunks')
                        if size > 8192 or size % 2 or total + size > 256000:
                            raise ValueError('invalid audio size')
                        pcm = self.rfile.read(size)
                        if len(pcm) != size or self.rfile.read(2) != b'\r\n':
                            raise ValueError('incomplete chunk')
                        total += size
                        if captured is not None: captured.extend(pcm)
                        stream.append(pcm)
                    if not total: raise ValueError('empty audio')
                    text = stream.finish()
                    if captured is not None:
                        try:
                            if voice_collector is not None: voice_collector.capture_if_armed(bytes(captured))
                            if voiceprint_shadow is not None: voiceprint_shadow.submit(bytes(captured))
                        except Exception:
                            pass
                    self.trace(turn, 'asr_stream', 'ok' if text else 'empty', started, audio_ms=round(total/32))
                    return self.respond(200, {'text': text})
                except (ValueError, TypeError, OSError):
                    self.close_connection = True
                    self.trace(turn, 'asr_stream', 'invalid_or_transport_error', started)
                    return self.respond(400, {'error':'invalid_stream'})
                except Exception:
                    self.close_connection = True
                    self.trace(turn, 'asr_stream', 'upstream_error', started)
                    return self.respond(502, {'error':'streaming_unavailable'})
                finally:
                    if stream is not None:
                        try: stream.close()
                        except Exception: pass
            if self.path in ("/api/voiceprint/arm", "/api/voiceprint/stop"):
                if not self.voice_control_allowed(): return
                if voiceprint_shadow is None: return self.respond(503, {"error":"voiceprint_unavailable"})
                try:
                    body = self.read_json()
                    result = (voiceprint_shadow.arm(body.get("count", 3), body.get("seconds", 600))
                              if self.path.endswith("/arm") else voiceprint_shadow.stop())
                    return self.respond(200, result)
                except (ValueError, TypeError, json.JSONDecodeError):
                    return self.respond(400, {"error":"invalid_request"})
                except Exception:
                    return self.respond(503, {"error":"voiceprint_unavailable"})
            if self.path in ("/api/voice-capture/arm", "/api/voice-capture/stop"):
                if not self.voice_control_allowed(): return
                try:
                    body = self.read_json()
                    result = (voice_collector.arm(body.get("count",5), body.get("seconds",600))
                              if self.path.endswith("/arm") else voice_collector.stop())
                    return self.respond(200, result)
                except (ValueError, TypeError, json.JSONDecodeError):
                    return self.respond(400, {"error":"invalid_request"})
            if self.path in ("/api/asr", "/api/tts"):
                if not self.authorized():
                    self.close_connection = True
                    return self.respond(401, {"error": "unauthorized"})
                if speech is None:
                    return self.respond(503, {"error": "speech_unavailable"})
                turn, started = self.trace_id(), time.perf_counter()
                stage = 'asr' if self.path == '/api/asr' else 'tts'
                try:
                    if self.path == "/api/asr":
                        size = int(self.headers.get("Content-Length", "0"))
                        if size <= 0 or size > 640000 or size % 2:
                            self.close_connection = True
                            self.trace(turn, stage, 'invalid_audio_size', started)
                            return self.respond(413, {"error": "invalid_audio_size"})
                        pcm = self.rfile.read(size)
                        if len(pcm) != size:
                            raise ValueError("incomplete audio")
                        text = timed_call("asr", speech.recognize, pcm)
                        self.trace(turn, stage, 'ok' if text else 'empty', started, audio_ms=round(len(pcm)/32))
                        if voice_collector is not None:
                            try:
                                voice_collector.capture_if_armed(pcm)
                            except Exception:
                                # Sampling is optional and must never break voice replies.
                                pass
                        if voiceprint_shadow is not None:
                            try:
                                voiceprint_shadow.submit(pcm)
                            except Exception:
                                # Experimental matching must never break ASR.
                                pass
                        return self.respond(200, {"text": text})
                    body = self.read_json()
                    pcm = timed_call("tts", speech.synthesize, body.get("text"))
                    self.trace(turn, stage, 'ok', started, audio_ms=round(len(pcm)/32))
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/pcm")
                    self.send_header("Content-Length", str(len(pcm)))
                    self.end_headers()
                    self.wfile.write(pcm)
                    return
                except (ValueError, TypeError, json.JSONDecodeError):
                    self.trace(turn, stage, 'invalid_request', started)
                    return self.respond(400, {"error": "invalid_request"})
                except SpeechError as exc:
                    self.trace(turn, stage, 'error', started, code=exc.code, provider_http_status=exc.http_status)
                    return self.respond(502, {"error": "speech_unavailable"})
            if self.path != "/api/chat":
                return self.respond(404, {"error": "not_found"})
            if not self.authorized():
                return self.reject_unauthorized()
            turn, started = self.trace_id(), time.perf_counter()
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 8192:
                    return self.respond(413, {"error": "invalid_body_size"})
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("请求必须是对象")
                session_id, message_id, text = (body.get(k) for k in ("session_id", "message_id", "text"))
                if not all(isinstance(v, str) and v.strip() for v in (session_id, message_id, text)):
                    raise ValueError("缺少有效字段")
                if len(session_id) > 100 or len(message_id) > 100 or len(text) > 2000:
                    raise ValueError("字段过长")
                result = timed_call("chat", service.chat, session_id, message_id, text)
                self.trace(turn, 'chat', 'ok', started)
                return self.respond(200, result)
            except (ValueError, TypeError, json.JSONDecodeError):
                self.trace(turn, 'chat', 'invalid_request', started)
                return self.respond(400, {"error": "invalid_request"})
            except ModelError:
                self.trace(turn, 'chat', 'error', started, code='model_unavailable')
                return self.respond(502, {"error": "model_unavailable"})

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    configure_trace_file()
    key = os.environ.get("COMPANION_MODEL_API_KEY", "")
    if not key:
        raise SystemExit("请设置 COMPANION_MODEL_API_KEY")
    base = os.environ.get("COMPANION_MODEL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model = os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash")
    db = Path(os.environ.get("COMPANION_DB_PATH", "companion.db"))
    host = os.environ.get("COMPANION_HOST", "127.0.0.1")
    port = int(os.environ.get("COMPANION_PORT", "8080"))
    token = os.environ.get("COMPANION_DEVICE_TOKEN", "")
    if host not in ("127.0.0.1", "localhost", "::1") and not token:
        raise SystemExit("对局域网开放时请设置 COMPANION_DEVICE_TOKEN")
    embedding_model = os.environ.get("COMPANION_EMBEDDING_MODEL", "").strip()
    embedder = OpenAIEmbedding(base, key, embedding_model) if embedding_model else None
    service = CompanionService(db, OpenAICompatibleModel(base, key, model), embedder=embedder)
    collector = VoiceSampleCollector(Path(os.environ.get("COMPANION_VOICE_SAMPLE_DIR", Path(__file__).resolve().parent / "voice_samples")))
    shadow = None
    if os.environ.get("COMPANION_VOICEPRINT_SHADOW") == "1":
        try:
            from voiceprint import VoiceprintEngine, VoiceprintShadow, load_profile
            shadow = VoiceprintShadow(VoiceprintEngine(), profile_loader=load_profile)
        except Exception:
            # Optional recognition must not prevent the normal companion from starting.
            print("声纹实验不可用，语音和对话服务继续启动。", flush=True)
    realtime_factory = None
    if os.environ.get('COMPANION_STREAM_ASR') == '1':
        from realtime_asr import RealtimeASR
        realtime_factory = lambda: RealtimeASR(base, key)
    handler = make_handler(service, token, QwenSpeech(base, key), collector, shadow, realtime_factory)
    control_port = int(os.environ.get("COMPANION_CONTROL_PORT", "8081"))
    control = ExclusiveHTTPServer(("127.0.0.1", control_port), handler)
    threading.Thread(target=control.serve_forever, daemon=True, name="local-control").start()
    ExclusiveHTTPServer((host, port), handler).serve_forever()


if __name__ == "__main__":
    main()
