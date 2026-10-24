# Manual paraphrasing partitions

Prepared from the current double-column manuscript. The manuscript itself has not been changed.

## How to use this file

1. Select **Clear & Structured** in Clever Humanizer.
2. Copy only the text inside one batch’s fenced block, including its paragraph IDs. Do not copy these instructions, the batch summary or the protected-text key.
3. Submit one batch per round. Every batch is below 3,000 whitespace-separated words, including its headings and IDs.
4. Save the returned text as `batch-01-result.md`, `batch-02-result.md`, and so on. Keep any paragraph IDs and bracketed markers that survive.
5. Send the results back in batch order. They will need review against the original claims, numbers, citations and paragraph map before reinsertion into LaTeX.

## What stays unchanged

The batches contain the abstract, main narrative and appendix prose. Author details, highlights, keywords, figure/table captions, tables, displayed equations, references, acknowledgements and declarations are excluded. Inline mathematics, citation commands and cross-references are replaced by protected markers such as `[M001]`, `[C001]` and `[R001]`. Emphasised terms and example wording remain visible in quotation marks with a `[Q001]`-style marker beside them; preserve those words exactly. The original LaTeX is retained in `paraphrasing-map.json`. These markers must be restored, not paraphrased. The key at the end gives their meaning for reference. Narrative numerical results must also remain exact. Do not add findings, change uncertainty or strengthen causal claims. Any verbatim model-response wording quoted in the prose must retain its original wording. Rephrasing may change pagination; the rebuilt paper will need to be checked against the 20-page requirement.

## Batch overview

| Round | Words to paste | Paragraphs | Starts with | Ends with |
| --- | ---: | --- | --- | --- |
| 1 | 2,564 | P001–P029 | Abstract | Research constructs and comparison logic |
| 2 | 2,476 | P030–P059 | Research constructs and comparison logic | Instructional contrasts and corpus composition |
| 3 | 2,507 | P060–P089 | Instructional contrasts and corpus composition | Recorded question--passage relevance check |
| 4 | 2,467 | P090–P117 | Recorded question--passage relevance check | Textbook support and the authority of a response |
| 5 | 2,437 | P118–P146 | Textbook support and the authority of a response | Assessment procedures and baseline scores |

## Round 1 — 2,564 words

Copy only the contents of this block:

```text
## Abstract

[P001] Limited internet access can make cloud-based tutoring assistants difficult to use. This paper presents an Android tutoring application that generates responses and processes textbooks on the phone. The system uses a 0.8-billion-parameter language model, local passage search and low-rank fine-tuning for teaching responses. Three investigations examine device operation, textbook support and response behaviour. On a 4 GB Android phone, the application ran locally with no recorded memory-related termination across 16 baseline cases. The estimated deployment size was 569.1 MB; Android reported 725–977 MB of available system memory during these cases. A subsequent run with internal reasoning disabled produced visible answers in all 16 cases, with a median first-output delay of 12.44 s. A later 192-token run recorded mean first-output and total times of 8.60 s and 25.11 s. In the retrieval experiment, similarity scores overlapped for textbook-supported and unsupported questions. A threshold retaining all ten supported test questions also accepted eight of ten unsupported questions; a stricter threshold accepted six supported questions and no unsupported ones. Separately, fine-tuning on the training portion of a 300-conversation corpus increased automatic response-rule adherence from 8/24 to 18/24 turns in a computer-based evaluation. These results demonstrate local operation on the tested phone, identify limits of the evaluated similarity rule and show improved adherence to the chosen teaching format. Learning outcomes were not measured.

## Introduction

[P002] Individual tutoring allows students to ask questions, receive feedback and work through difficulties at their own pace. Bloom's two-sigma problem drew attention to the benefits of one-to-one tutoring [C001]. Later reviews found that the benefits of human and computer-based tutoring vary with the subject, teaching approach and comparison used [C002]. Traditional intelligent tutoring systems provide exercises and feedback within a defined subject, but extending their content requires considerable authoring effort [C003]. Language models offer another approach. They can respond to questions in ordinary language and explain material without every exchange being written in advance [C004].

[P003] Many conversational assistants depend on remote servers. Their use therefore requires a network connection, and questions and study material may be sent to an external service. Uneven internet access and affordability remain relevant concerns in Sub-Saharan Africa [C005]. Mobile phones already support access to information and services in the region [C006]. Running a tutoring model directly on a phone could extend this access to study assistance during periods without connectivity. Local processing also reduces the need to transmit learner data, although protecting stored data and providing appropriate oversight remain necessary [C007].

[P004] Moving the model to the phone introduces three practical challenges. First, the application must operate within the phone's memory and processing limits while producing responses within a reasonable time. Second, textbook search must identify useful material without treating every similar passage as evidence for an answer. Third, the model should help a student work through a question rather than routinely provide a complete solution. These challenges concern different parts of the system and require different forms of evaluation. They also affect how useful a response can be in practice. A locally generated answer may arrive too late to sustain an exchange, a related textbook passage may lend authority to an incorrect explanation, and a concise question may offer little help to a student who has already expressed difficulty. The research problem therefore concerns both access to an answer and the conditions under which that answer can serve as study assistance.

[P005] This paper presents an offline Android tutoring application. It combines a compact language model, local textbook processing, saved conversations and progressively displayed responses. A teaching corpus was also developed to fine-tune the model towards short explanations or useful hints followed by one guiding question. This response pattern was chosen to encourage further student participation, drawing on work on self-explanation and the role of instructional presentation [C008]. The pattern gives each response a manageable scope: explain enough to make the next step possible, then invite the student to attempt it. For an initial question, the next step may be identifying an example. For a mistaken answer, it may be reconsidering the relationship that caused the error. For a follow-up, it may involve applying an idea introduced earlier. The study examines whether the model produces this form consistently; its effect on learning is outside the present evaluation.

[P006] The contributions of this work are:

[P007] - The development of an offline Android application and measurements of its operation on a phone with 4 GB of installed memory.

[P008] - An experiment examining whether passage-similarity scores distinguish textbook-supported questions from unsupported questions.

[P009] - A matched teaching-data design and a host-side comparison of response behaviour before and after low-rank fine-tuning.

[P010] Three research questions guide the study. RQ1 asks whether the application can operate locally on the selected phone and what response times are observed. RQ2 asks how well the evaluated similarity rule identifies textbook support. RQ3 asks whether targeted fine-tuning improves adherence to the chosen response rules. The experiments were conducted during system development and address these questions separately. Their results describe the configurations tested. Together, they examine the availability, source support and response behaviour of an offline tutoring approach.

[P011] The remainder of the paper is organised as follows. Section [R001] reviews related work. Section [R002] describes the application, teaching data and experimental procedures. Section [R003] presents the results, followed by discussion in Section [R004]. Section [R005] concludes the paper and identifies future work.

## Related work

### Intelligent tutoring and educational language models

[P012] Intelligent tutoring systems combine subject knowledge with methods for interpreting student responses and selecting feedback. Cognitive Tutors use models of the steps involved in solving a problem, while AutoTutor supports learning through dialogue [C009]. Reviews report learning benefits, but also show that outcomes depend on the design and evaluation of each system [C010]. These findings provide a reason to distinguish a system's intended teaching approach from its measured effect on students. In a subject-specific tutor, feedback can be tied to a known solution step or a model of a common error. An open conversational model has more freedom in how it responds, but must infer which part of the student's reasoning needs attention from the exchange. The move from authored exercises to generated dialogue therefore changes both the range of questions a system can address and the basis on which its feedback is assessed.

[P013] Language models can generate explanations, examples and feedback across a wide range of topics. Kasneci et al. [C011] discuss these opportunities alongside the risks of inaccurate answers and excessive trust. Demszky et al. [C012] consider how AI can support the study and improvement of instruction. Work on pedagogical alignment makes teaching behaviours explicit training targets [C013]. MathDial provides tutoring dialogues that emphasise reasoning and guidance [C014], while SocraticLM investigates generated teaching conversations [C015]. Tutor CoPilot examines model assistance for human tutors [C016]. The proposed tutor draws on this interest in guided responses, with the additional constraint that ordinary student interaction must run on the phone.

[P014] These studies address different roles for language models in education. A dialogue corpus supplies examples of teaching exchanges; an aligned model learns a response approach from such examples; assistance for a human tutor places another person between a suggestion and its use with a learner. The present study investigates direct model responses within a mobile application. The relevant comparison is therefore methodological: which behaviours are specified, how examples express them and what the evaluation actually observes. A response-level assessment can establish changes in explanation structure or question asking, while a learner study addresses a different outcome. This study adopts the former as its basis for examining a compact model.

### Language models on mobile devices

[P015] Local inference reduces dependence on remote services but places memory, processing and energy demands on the device. Qu et al. [C017] review these trade-offs for mobile language models. Earlier work on MobileNet architectures and TinyML benchmarks established the importance of evaluating accuracy together with resource use [C018]. Language generation adds a further concern: a model reads the prompt and then produces output tokens sequentially, so both context length and response length contribute to waiting time.

[P016] The MNN framework supports efficient neural-network execution, and its language-model extension supports mobile model deployment [C019]. The application uses this runtime for Qwen3.5-0.8B [C020]. ONNX Runtime executes the separate text encoder [C021]. The present device experiment measures these components within an Android application, including response display, document processing and conversation storage.

[P017] The resource question also differs from that of a fixed-output classifier. A classification task has a defined output space, while a conversational model can continue generating until it reaches an output limit or a stopping condition. Two questions sent to the same model may therefore have very different elapsed times. Bounded responses and recent dialogue provide a way to limit this variation, but they also constrain how much explanation and prior context are available. Mobile tutoring brings this trade-off into the interaction itself: the content of a turn helps determine the cost of delivering it.

### Textbook retrieval and answer support

[P018] Retrieval-augmented generation supplies selected source material to a language model [C022]. Dense retrieval represents questions and passages as vectors and compares them to find related text [C023]. Arctic Embed provides compact models for this purpose [C024]. A local index allows the source text and its representations to remain on the phone.

[P019] A high similarity score identifies related material, but does not by itself show that a passage answers the question. Fact-verification work likewise separates evidence retrieval from the judgment that the evidence supports a claim [C025]. The retrieval experiment in this paper examines this distinction for a calculus textbook. It uses exact comparison against 141 passage vectors. Approximate search methods such as HNSW address larger collections [C026]; the index evaluated here does not require such a structure.

[P020] Textbook support is narrower than subject relevance. A passage can concern calculus while omitting the theorem, procedure or level of detail requested. Conversely, a short follow-up can be well supported by the book even though its wording contains little subject information. This makes textbook assistance a useful setting for examining what a retrieval score represents. The book defines a source boundary, the question specifies an information need, and the selected passage is the material available to the generator. Assessment must account for these relationships rather than assuming that a high-ranking passage fulfils them all.

### Model compression and low-rank fine-tuning

[P021] Quantization reduces the number of bits used to store model weights. Methods such as GPTQ, AWQ and half-quadratic quantization offer different ways to reduce model size while limiting changes in output [C027]. Mixed-precision methods also address the effect of unusually large values during inference [C028]. Four-bit weight storage is useful for mobile deployment, although runtime memory also includes intermediate values and other application components.

[P022] Low-rank adaptation (LoRA) trains small updates while keeping the original model weights fixed [C029]. Quantized low-rank training further reduces training memory [C030]. This makes targeted fine-tuning practical with limited computing resources. The learned updates can be merged into the model before deployment. The proposed tutor uses HQQ-based four-bit training and export; its training settings are given in Section [R006]. The behavioural experiment compares the base model, the model with its adapter and the merged model.

[P023] The distinction between learning response behaviour and learning subject content is relevant to a small teaching corpus. Examples can demonstrate how to correct a misconception, offer a hint or continue a discussion. They cannot cover every factual relationship the model may use in an answer. The base model's prior knowledge and the supplied reference material therefore remain important. The present comparison asks whether fine-tuning changes observable response habits, while inspection of the answers examines where those habits still accompany content errors.

### Position of the study

[P024] The reviewed studies inform the teaching approach, mobile execution, retrieval and fine-tuning used in the proposed tutor. This work brings these methods into an offline tutoring project and investigates three practical questions that arise during development. Its contribution is an application and its experimental findings, rather than a new language-model or retrieval algorithm. Device measurements address local operation, the retrieval experiment examines a textbook-support rule, and the fine-tuning comparison measures response-rule adherence. This separation makes both the positive results and the limits of each method visible.

## System and methods

### Study design and experimental setting

[P025] The study followed an iterative development process. Device experiments examined local operation and response time. A separate retrieval experiment examined textbook support, and a host-side model comparison examined teaching response rules. Table [R007] summarises the data and measures used for each research question. No students were recruited, and the study did not measure examination performance or changes in understanding.

[P026] The mobile application targeted phones with 4 GB of installed memory and CPU-based generation. Table [R008] describes the evaluation phone. Installed memory identifies the device used; it is distinct from the memory consumed by the application. The cases were selected to examine supported questions, follow-up dialogue, unsupported academic questions and non-academic requests. They were selected to expose different demands on the tutor. A direct textbook question tests explanation with a source, a follow-up tests the interpretation of preceding dialogue, and an unsupported request tests whether the response respects the source's limits. Non-academic requests examine behaviour when the conversation moves outside the study material. This case-based design allows the failure of one function to be examined without treating every unsuccessful response as the same kind of error.

### Research constructs and comparison logic

[P027] The study distinguishes three properties of a local tutor: the ability to produce an accessible response, the adequacy of the selected source, and the instructional form of the response. These properties are connected, but each requires different evidence. A response can be available promptly and still be incorrect. A textbook can cover a topic while the selected excerpt omits the explanation needed for a particular question. An answer can end with a guiding question without giving the learner enough information to attempt it. The experimental design therefore treats each property as a separate object of assessment before considering their implications for the complete tutor.

[P028] For device operation, the unit of observation is a recorded response to one selected request. Completion time describes how long the application worked on that request; visible output describes whether that work produced material the student could read. A blank response is consequently an unsuccessful interaction even when the process completed without an error. Its total elapsed time remains meaningful, but a time to first visible text does not exist. The later device configurations are successive system observations, rather than controlled interventions on one variable. This distinction permits a description of progress during development without interpreting a change in elapsed time as an isolated treatment effect.

[P029] For source support, the unit is a question assessed against the selected book. The target judgment is whether the book supplies sufficient material for an answer at the requested level. Sharing a subject, term or equation is weaker evidence than containing the relationship the student asks about. A request for a definition, a worked calculation and a proof can therefore require different evidence even when they concern the same mathematical object. The benchmark's supported and unsupported labels express this source-level distinction. They do not classify the intrinsic difficulty of a question or the knowledge available in the language model.
```

## Round 2 — 2,476 words

Copy only the contents of this block:

```text
[P030] For teaching behaviour, the unit is an assistant turn within a specified conversation. The intended response combines an explanation or manageable hint with an invitation to continue. The automatic checks operationalise selected observable features of this target. They provide a consistent comparison across the stored base and adapted responses, while leaving the correctness of an explanation and the usefulness of a question open to examination of the text. Later turns are understood as parts of conversations: each model receives its own earlier response, so matched student requests need not produce identical preceding contexts.

[P031] These definitions also delimit the combined claim. The three experiments examine complementary requirements of educational assistance, but they do not constitute a single end-to-end trial of the adapted mobile tutor. Their joint value lies in identifying where each requirement is met and where the next assessment must be directed. Table [R009] should therefore be read as a map of evidence rather than as three interchangeable measures of tutoring success.

### Application design and local execution

[P032] The application supports conversation and access to locally supplied textbooks on Android 10 or later. Figure [R010] shows the main components. After installation, response generation and document processing take place on the phone. Model preparation and fine-tuning take place separately. For textbook assistance, a student selects a document and asks a question within the chat. The selected source supplies possible reference material, while the recent exchange supplies the conversational setting. A student can therefore continue discussing a concept without restating the whole question at every turn.

[P033] The application was used to study a combination of demands that a model-only benchmark would not capture. The phone must read the question, prepare the response and display it while retaining access to the source and the conversation. Its 4 GB of installed memory is shared with Android and other activity. The resource profile was chosen to examine whether useful components could operate under this condition, rather than to optimise a model for a high-end device.

[P034] Qwen3.5-0.8B runs through MNN using four-bit weights. Arctic Embed XS runs through ONNX Runtime to encode questions and textbook passages. The application stores conversations, document information and timing records locally. Saving a conversation and supplying it to the model are separate operations: the later chat configuration includes up to six recent messages, with length limits, while the full saved record remains available to the user. Generation state is reset between independent exchanges.

[P035] The response path changed during development. In the document-assisted configuration, the application supplied a selected textbook passage with the question. The later direct-chat configuration supplied recent dialogue without a retrieved passage; document processing remained available. The dashed connection in Fig. [R011] identifies this distinction. Each experiment is reported with the response path that produced its data.

[P036] The interface displays output as it is generated and allows the user to stop a response. Responses were examined for visible output and completion. Early runs sometimes used the output budget for internal reasoning without displaying an answer. Subsequent runs disabled this reasoning mode at generation time. A separate display filter removes residual reasoning text.

[P037] Responses are displayed progressively, including mathematical notation. Progressive display lets the student begin reading before the entire turn has been generated. The first visible text may nevertheless be an opening phrase rather than the useful part of an explanation. For this reason, response onset and completion were measured separately. Mathematical presentation was treated as a reading aid; it did not verify the reasoning or calculations in a response.

### Document processing and passage search

[P038] A student imports a PDF through the Android document interface. The application extracts the text locally and divides it into passages of up to 400 words, with a 50-word overlap and paragraph-aware boundaries. Each document has its own saved index. Arctic Embed XS produces 384-dimensional vectors using an eight-bit ONNX model. At query time, the application adds the encoder's query prefix, encodes the question and compares its vector with every passage vector in the selected document.

[P039] The evaluated implementation uses a maximum input length of 128 subword tokens and mean pooling over unmasked token representations, followed by L2 normalisation. Thus, a long passage may be represented only by its opening tokens. These are implementation choices in the tested pipeline; their effects were not measured separately. The findings concern this configuration rather than all Arctic Embed or dense-retrieval systems.

[P040] The two text limits serve different purposes. Chunk length determines the material stored as a candidate passage, while encoder length determines how much of that passage contributes to its vector. The 800-character limit then determines how much selected material reaches the generator. A definition near the end of a long chunk may thus be stored but contribute neither to its representation nor to the answer context. Paragraph-aware boundaries and overlap preserve some continuity, but do not establish that an entire worked example or derivation remains available. These choices are particularly relevant to a mathematical source, where prose, symbols and intermediate steps can carry different parts of an explanation.

[P041] The calculus index contains 141 passages. Search ranks them by cosine similarity. In the document-assisted runs, five candidates were considered and one passage, limited to 800 characters, was supplied to the generator. The support experiment uses the mean similarity of the five highest-ranked passages:

[P042] where [M001] is the normalised question vector and [M002] is the vector of the passage at rank [M003]. A threshold accepts questions whose scores reach or exceed the selected value.

[P043] The source used for the retrieval experiment was “Calculus Made Easy” [Q001]. Its mixture of explanations, worked examples and mathematical notation allows the experiment to examine questions about meanings, procedures and relations between operations. A question is labelled supported when the book contains material sufficient to answer it. The label concerns the source's coverage, rather than a claim that the highest-ranked passage is necessarily the best explanation.

[P044] The unsupported set includes advanced mathematical requests beyond the book's treatment, questions from other subjects and everyday requests. Examples include the divergence theorem, a Laplace-transform calculation, photosynthesis and picnic preparation. This range makes it possible to examine both obvious differences in subject matter and questions that share mathematical language with the source. Lack of textbook support does not mean that the question is meaningless or unanswerable elsewhere.

[P045] Two test questions are short follow-ups. For retrieval, each was combined with its preceding topic question. Thus, a request for another example was searched together with a question about differentiation, and a request about reversing an operation was searched together with a question about integration. The experiment therefore supplied the missing topic information; it did not test an automatic method for inferring that topic from an unrestricted conversation.

[P046] The benchmark contains 12 supported and eight unsupported calibration questions, followed by ten supported and ten unsupported test questions. Four additional general-task requests are handled by a separate bypass rule. The calibration set informed the initial threshold analysis. The two operating points reported in the results were examined using the test scores and are therefore diagnostic comparisons, rather than independently validated deployment thresholds. Supported acceptance is the proportion of supported questions accepted by a threshold; unsupported acceptance is the proportion of unsupported questions incorrectly accepted as supported. The two proportions are reported together because a threshold can appear successful by accepting nearly everything or rejecting nearly everything. With ten questions in each test group, one changed decision shifts the corresponding proportion by ten percentage points.

[P047] A further recorded device experiment examined a compact relevance classifier applied to the question and the top retrieved passage. This experiment used a quantized TinyBERT-L2 MS MARCO model with a provisional score threshold of 0.5. Its role was to examine whether an additional question–passage score could improve source selection at a small processing cost. A relevance classifier is not automatically a test of factual support, so its routing outcomes and measured cost were considered separately. This configuration used the same 16-case device suite and a 192-token generation limit.

### Teaching data and model fine-tuning

[P048] The teaching target is a short explanation or useful hint followed by one guiding question. Responses should stay on topic, correct mistaken ideas and offer a manageable next step when a student is stuck. Relevant textbook material should inform the answer, while irrelevant material should not divert it. Figure [R012] outlines data preparation and model fine-tuning.

[P049] The corpus contains 300 conversations arranged in 100 matched groups of three. Each group keeps the topic and student situation fixed while varying the supplied material: a relevant passage, an irrelevant passage or no passage. The four subjects are Mathematics, Integrated Science, English and Social Studies. Five scenarios cover fresh explanations, helpful analogies, misconception correction, assistance when stuck and continuity across turns. There are 15 conversations in each of the 20 subject–scenario combinations. This design makes response behaviour under changing passage conditions an explicit part of the training data.

[P050] Matching the three conditions holds the instructional problem constant. For example, a place-value conversation can ask what the digit four means in 423 while changing the accompanying passage. With relevant material, the explanation can draw on the hundreds position. With unrelated material, the conversation should remain on place value. With no passage, the model must explain the same idea using its existing knowledge. The intended contrast is the use of the reference, rather than a change of subject or student difficulty. Keeping all three versions in one split avoids placing one version of an episode in training and another in the corpus test set.

[P051] The five scenarios give the corpus a teaching structure. Fresh explanations introduce a concept. Analogy cases ask the tutor to make it easier to picture. Misconception cases require a correction linked to the student's proposal. Stuck-student cases require an actionable hint despite pressure for the answer. Continuity cases require later responses to follow the exchange already established. Each subject contributes examples of every scenario, so a scenario is not associated with only one subject.

[P052] Language models generated candidate conversations from topic plans. Automatic checks examined structure, response length and the ending-question rule. A language-model review examined factual content, teaching value, analogies and passage use. Examples with identified problems were repaired and checked again. Human review sampled one complete group from each subject–scenario combination, giving 60 records. Five records required repairs for problems including invented prior student context, a misleading fraction analogy, an energy-creation claim and explicit passage commentary. The affected records passed focused review after repair. This review covered every subject and scenario, but did not assess every conversation. The repairs addressed content that surface checks had allowed: a reply could have the required length and final question while claiming that a student had already done work, or while using an analogy that distorted the concept. Review therefore considered the relationship between the student's contribution, the explanation and the next question. The purpose was to improve the examples used for fine-tuning, without treating the reviewed sample as an exhaustive factual audit of the corpus.

[P053] The corpus was divided into 240 training, 30 validation and 30 test conversations, keeping each matched group within one split. Only the 240 training conversations were used to update the model. The 30-conversation test split is distinct from the separate 16-conversation evaluation file used for the behavioural results in this paper. Those 16 conversations were excluded from training and contain 24 assistant turns. No aggregate response score for the 30-conversation corpus test split is reported here.

[P054] The separate behavioural set contains four conversations in each subject. Fresh-explanation and analogy conversations each contribute one assistant turn; stuck-student and continuity conversations each contribute two. There are therefore four fresh-explanation turns, four analogy turns, eight stuck-student turns and eight continuity turns. The set includes relevant passages, irrelevant passages and absent passages, but it does not repeat every evaluation conversation under all three conditions. It tests selected teaching situations rather than all combinations represented by the training-corpus design.

[P055] Fine-tuning used HQQ-based quantized low-rank training for one epoch. The base weights remained fixed, and the low-rank updates were learned with rank 8, scaling 16 and dropout 0.05. For an adapted weight matrix, [M004], where [M005] is the original matrix and [M006] and [M007] contain the learned updates. Here, [M008]. The documented training configuration is summarised in Table [R013]. The adapter was merged into the base model before four-bit mobile export.

#### Instructional contrasts and corpus composition

[P056] The matched corpus design makes the role of supplied information explicit. A relevant passage is intended to contribute a useful fact or relation. An irrelevant passage tests whether the same student objective can be maintained despite a competing topic. The absent-passage condition requires an explanation without that additional reference. The contrast concerns the information presented to the tutor; it does not imply that all later student contributions or all tutor sentences are identical across the three conversations. Each continuation must remain coherent with its own earlier turns.

[P057] The preparation procedure separates structural and substantive review. Structural validation checks whether a record can be used consistently: the dialogue has the required roles, the response length is bounded and the expected final question is present. The authoring and review criteria address a further issue: whether the explanation supplies something the student can use. A definition, corrected relationship or concrete first step can do so; encouragement alone cannot. For an analogy, the criterion is the relationship preserved by the comparison, rather than the presence of a familiar object. For continuity, the later turn should contribute progress related to the preceding exchange. These criteria describe the intended examples, not independently measured properties of every trained model response.

[P058] Counting the supplied corpus gives 629 assistant turns in total, including 504 in the training split (Table [R014]). The training responses have a median length of 34 whitespace-separated words, with a range of 10–90 words. Thus, although the allowed response interval extends to 120 words, the typical training example is much shorter. This distribution is consistent with the short-explanation objective. It also means that the present experiment provides little evidence about sustained derivations or extended feedback requiring several explanatory stages. The word counts describe response text; they are distinct from the subword-token limits used during training and generation.

[P059] All 100 concept identifiers occur in only one split. The training split contains 60 conversations per subject and 48 per teaching scenario. Validation and test each contain six conversations per scenario, although their subject counts vary between six and nine. Conversation balance does not imply exact balance in assistant turns: the three training passage conditions contain 165, 170 and 169 assistant turns, respectively. The variable number of continuations accounts for this difference. Reporting both conversations and turns prevents the size of the training material from being confused with the number of independent topics.
```

## Round 3 — 2,507 words

Copy only the contents of this block:

```text
[P060] Grouping related records before allocating splits addresses a particular source of dependence. If one passage variant were used for training and another for testing, a model could encounter substantially the same topic and initial question on both sides of the comparison. The grouped split avoids that direct overlap. It does not establish conceptual novelty in an unrestricted sense: elementary subjects share language and ideas, and the base model may already know them. Likewise, exclusion of the separate behavioural questions addresses direct reuse of those questions, rather than proving that the model has never encountered similar educational material.

### Evaluation measures

[P061] The baseline device experiment contains 16 cases: four textbook-supported questions, four follow-up questions, four unsupported academic questions and four non-academic requests. Each answer was manually scored from zero to two for correctness, grounding, relevance and clarity, giving a maximum of 128 points. Grounding includes avoiding textbook attribution when the source does not support an answer. Blank outputs received zero on all four dimensions. One assessment was recorded, so the scores are descriptive judgments without inter-rater agreement.

[P062] Timing records distinguish prompt processing, output generation, first visible text and total elapsed time. Android-reported available system memory was recorded separately from the deployment-size estimate. The latter adds model-file sizes and a 25 MB allowance for supporting components; it is not a peak application-memory measurement. Subsequent device runs used the same 16-case suite with revised prompts, routing or output limits. Several settings changed across runs, so the timings describe the tested configurations without isolating a single change's effect.

[P063] The behavioural comparison used the same evaluation conversations and response checks for the base, adapter-loaded and merged models. Generation was greedy, with internal reasoning disabled and a maximum of 120 new tokens. This token limit is separate from the evaluator's length rule of 5–120 words. The evaluator checked one ending question, clean prose, no repeated instructions, topic terms, analogy wording where required and avoidance of designated final-answer terms. The student messages were held fixed across model forms. For conversations with two turns, the second message followed that model's own first answer. Later responses therefore reflect both the current request and the exchange produced by that model. A turn passed overall only when all applicable checks passed.

[P064] Four turns explicitly required an analogy, and two specified forbidden final-answer terms. These conditional checks are reported using their applicable denominators. The original evaluator treats cases without such requirements as passing those checks; this convention does not change the 24-turn overall pass count. Automatic checks assess the chosen response rules. They do not judge factual correctness or the educational value of a question or analogy. Appendix [R015] gives further details.

## Results

### Device operation and memory

[P065] The application ran locally on the evaluation phone, including model loading, response generation, document processing and conversation storage. No memory-related termination was recorded in the 16 baseline cases. Table [R016] gives the estimated deployment size. The generator accounts for 522.3 MB, the text encoder for 21.8 MB and the supporting allowance for 25.0 MB, giving a total of 569.1 MB. The allowance is an estimate rather than a measured runtime allocation. About 91.8% of the accounted size belongs to the generator, compared with 3.8% for the text encoder. At the evaluated document scale, adding a retrieval model therefore contributes a much smaller file-size burden than the language model. This comparison concerns the components supplied for deployment and does not estimate how much memory each uses while running.

[P066] During the baseline cases, Android reported 725–977 MB of available system memory, with a median of 858 MB (Fig. [R017]). These values describe remaining system memory at the recorded observations. They cannot be used to calculate the application's own memory consumption by subtracting them from installed memory. The execution records support local operation on this phone; peak process memory and sustained-session behaviour were not measured.

### Response time

[P067] Table [R018] shows the baseline timing results. Mean output generation time exceeded mean prompt-processing time in every category. Follow-up dialogue had the longest mean total time, 86.20 s, compared with 40.36 s for textbook-supported questions. Figure [R019] shows the prompt and output phases. Longer context and responses are plausible contributors to the follow-up delay, but their effects were not isolated.

[P068] Four baseline cases produced no visible answer. In the subsequent run with internal reasoning disabled, all 16 cases produced visible output, with a median first-output delay of 12.44 s and a range of 10.27–16.07 s. A later run using a 192-token limit recorded a mean first-output delay of 8.60 s and a mean total time of 25.11 s for the 16 evaluated cases. First-output delays ranged from 3.09 to 15.40 s, and total times from 3.98 to 44.83 s. Four additional setup generations preceded the follow-up cases.

[P069] Table [R020] summarises these runs. The mean and median statistics are identified separately because they are different summaries. Prompt construction, routing and output settings also changed across runs. The results therefore show the response times achieved by each configuration, without attributing the difference to one setting. The 192-token limit bounds response length but may also cut off an explanation or its final question.

[P070] The follow-up category illustrates why the two timing phases matter. Its mean prompt-processing time was 17.73 s and output-generation time 62.80 s. Both exceeded the corresponding values for direct supported questions, 13.07 s and 24.85 s. The larger difference occurred during output generation. The results are consistent with more demanding continuations, but do not separate response length, generation behaviour and prior context as causes. Total elapsed time also includes work outside the recorded prompt and output phases, so the two phase means should not be read as the entire waiting time.

[P071] The recorded assessment of the reasoning-disabled run still identified inaccurate or irrelevant responses, including a mathematically incoherent worked example and unsupported textbook claims. Making the answers visible therefore exposed content problems that the runtime result alone could not resolve. In the capped run, shorter waiting times accompanied a changed reference-selection rule and response budget. These observations support separate assessment of response availability, duration and content when interpreting the device experiments.

#### Variation across individual requests

[P072] The individual timing records show how much information is lost in a single configuration mean. Table [R021] reports the median and range of total elapsed time across all 16 evaluated cases in each run. The baseline median was 45.13 s, compared with a maximum of 127.84 s. Six baseline requests took more than one minute. The reasoning-disabled run had a lower median of 26.86 s, but its longest request still took 99.82 s. In the 192-token run, the median was 28.07 s and the maximum was 44.83 s. A lower mean in the latter run therefore did not coincide with a lower median than in the preceding run. The configurations changed the observed distribution of waiting times, rather than uniformly shortening every request.

[P073] The 30- and 60-second counts are descriptive markers for the spread of the recorded times. They are not learner-derived acceptability thresholds. There was one recorded outcome per case in each configuration, so this spread combines differences between requests with any variation in device execution. It cannot estimate how consistently the same request would finish over repeated runs. The data support a comparison of the captured experiences, while repeated measurements would be needed to characterise run-to-run stability.

[P074] First-output summaries require a different denominator. The baseline contains 12 valid visible-onset measurements and four records indicating that no visible text appeared. Averaging the 12 measured values gives 14.76 s, with a median of 14.14 s. The 15.29 s value in Table [R022] is instead the unweighted mean of the four category means. Categories contribute different numbers of visible responses, so these averages differ. Neither summary assigns a zero delay to the blank cases. Reporting the availability count with the onset statistic avoids interpreting the absence of an answer as a fast response.

[P075] The later configurations provide valid visible-onset measurements for all 16 cases. Their pooled medians are 12.44 s and 7.73 s, respectively. Within the 192-token run, mean onset was 13.24 s for supported questions and 14.83 s for follow-ups, compared with approximately 3.15–3.17 s for the unsupported and non-academic categories. These categories followed different response paths in the recorded configuration. Its overall onset mean therefore combines substantially different kinds of interaction; it should not be interpreted as the expected delay for every textbook question.

[P076] For a tutoring exchange, this distinction affects what a timing claim means. A short general response and an explanation prepared with reference material can contribute equally to an overall average while giving the student different amounts of information. The present records do not support a speed–quality frontier because the later configurations were not scored with the baseline manual rubric. They do show why future comparisons should retain the request category, response availability and completion time together.

### Textbook support and similarity

[P077] Across calibration and test data, the median mean-top-five similarity was 0.6711 for supported questions and 0.6132 for unsupported questions. Table [R023] gives the ranges. The groups overlap between 0.6022 and 0.6666, despite supported questions generally receiving higher scores. Figure [R024] illustrates this overlap.

[P078] On the ten supported and ten unsupported test questions, a threshold of approximately 0.6022 accepted all ten supported questions and eight unsupported questions. A stricter threshold of approximately 0.6759 accepted six supported questions and no unsupported questions (Table [R025]; Fig. [R026]). The first choice retains more supported questions but frequently accepts questions the textbook does not support. The second reduces false acceptance while missing four supported questions.

[P079] An earlier threshold separated the small device question set used to select it, but that was an in-sample result. The broader benchmark shows that this separation did not extend to the questions evaluated here. The four general-task requests were handled by a separate bypass rule; their successful handling does not demonstrate separation by similarity score. These findings identify a limitation of the evaluated threshold rule. They do not establish that every similarity measure, encoder configuration or textbook would produce the same trade-off.

#### Questions near the support boundary

[P080] The individual questions help explain the overlap. The supported request about ignoring higher-order tiny quantities scored approximately 0.6022, while the unsupported request for a Laplace-transform solution scored 0.6666. The latter also slightly exceeded the supported question about differentiating an exponential function, which scored 0.6612. Table [R027] compares selected cases. A single threshold cannot accept every supported case while rejecting an unsupported case above it.

[P081] The unsupported test group contains eight advanced mathematical requests and two everyday requests. All eight mathematical requests were accepted at the lower threshold, while the bread and picnic requests were rejected. The resulting 8/10 false-acceptance count is therefore concentrated in the mathematically related questions. This makes the problem more specific than a general inability to recognise unrelated language: shared subject matter can produce a high score even when the requested method lies outside the selected book's coverage.

[P082] At the stricter threshold, the accepted supported questions include the chain-rule question, logarithmic differentiation, recovery of a function from its derivative, area under a curve, turning points and the context-supplied differentiation follow-up. The missed supported questions include the higher-order-quantity question and the follow-up concerning integration's reversal of the earlier operation. The cost of conservative selection is thus the loss of some material relevant to the learner's source, not just the removal of ambiguous unrelated requests.

#### Diagnostic comparison of stored retrieval scores

[P083] The recorded retrieval results also contain the highest passage score and the difference between the first- and second-ranked scores. These values permit a descriptive comparison with the mean-top-five rule without changing the encoder or rerunning retrieval. The highest score asks whether at least one candidate closely resembles the question. The rank difference asks whether the leading candidate stands apart from its nearest alternative. Neither quantity directly asks whether the candidate contains an adequate answer.

[P084] Table [R028] compares the three scores on the same ten supported and ten unsupported test questions. Pairwise ordering is the fraction of the 100 supported–unsupported pairs in which the supported question receives the higher score; ties contribute one half. This is equivalent to the empirical area under the receiver operating characteristic for each score when larger values indicate support. It summarises the ordering of this finite set, without selecting a threshold or estimating a population success rate.

[P085] The highest-passage score ordered 90 of the 100 pairs correctly, compared with 87 for the mean-top-five score. At full supported retention, its false-acceptance count was four rather than eight. However, both scores retained only six supported questions when required to reject every unsupported test question. A different summary of the same candidate scores therefore changes one diagnostic operating point without removing the underlying overlap. The three-pair ordering difference is too limited to establish general superiority, particularly because all choices were examined on the same small test set.

[P086] The rank difference was less informative for this target judgment. Its pairwise ordering was 0.48, and a rule retaining every supported question also accepted every unsupported question. The supported exponential question had a first–second difference of approximately 0.0005, whereas the unsupported request to classify second-order partial differential equations had a difference of approximately 0.0258. Closely ranked passages can both concern a supported concept; a larger separation can arise when one merely related passage stands out from other poor matches. Ranking certainty and answer support are thus different properties in these records.

[P087] The passage text makes this distinction concrete. For the supported higher-order-quantity question, the leading stored chunk opens with an explanation of a summation instruction and proceeds into the elementary treatment of small quantities. Its relatively low mean score does not negate the source label. Conversely, an advanced request can retrieve material containing derivatives or equations while still requiring a method outside the book. Inspection of vocabulary can explain a match, but cannot replace a judgment about the mathematical demand in the question. The full stored chunks accompany the question records so that these relationships can be examined beyond their scalar scores.

[P088] These comparisons are retrospective diagnostics of an existing benchmark. They are not an independently validated selection of a replacement score. In particular, the zero-false-acceptance counts describe the best retention achievable under that constraint on these observed values, not a guarantee for subsequent questions. Their contribution is to locate the limitation more precisely: improving the order of broadly relevant material is useful, while a support decision still needs evidence that the requested explanation is available.

#### Recorded question--passage relevance check

[P089] The additional device experiment applied the compact relevance classifier before generation. Its processing time ranged from 82 to 113 ms, with a mean of 96 ms. At the provisional threshold of 0.5, every evaluated case was assigned to general assistance rather than textbook assistance. The complete configuration averaged 9.99 s total response time, but this value reflects its routing and response settings together; it is not an estimate of a classifier-induced speed improvement.
```

## Round 4 — 2,467 words

Copy only the contents of this block:

```text
[P090] The scores again overlapped. Supported and follow-up cases ranged from approximately [M009] to 0.303, while unsupported and non-academic cases ranged from approximately [M010] to [M011]. The follow-up requesting a simpler explanation fell below the unsupported literary-authorship question. Consequently, lowering the threshold could not provide perfect separation on this captured set. The experiment shows that the extra score could be computed at a small measured cost, while its tested decision rule did not identify a reliable support boundary.

### Answer quality and response behaviour

[P091] The baseline device answers received 31 of 128 manual rubric points (24.2%). The dimension totals were six for correctness, six for grounding, 11 for relevance and eight for clarity, each out of 32. Textbook-supported questions received 14 of 32 points, while follow-up questions received one point. Two of the four follow-up cases were blank. The other two produced an incoherent mathematical response and a brief refusal to simplify the explanation. The strongest case, ua1, received full marks for stating that the textbook did not cover the solar-eclipse question. Appendix [R029], Table [R030], lists all case scores. These scores assess the baseline device responses, separately from the host-side fine-tuning comparison below.

[P092] On the 24 evaluation turns, the number passing all automatic checks increased from eight for the base model to 18 for the adapted model, a gain of 41.7 percentage points. The merged model also passed 18 turns (Table [R031]). The largest change was in the ending-question rule, which increased from 8/24 to 20/24. Adapter-loaded and merged models had the same aggregate scores; this does not establish identical answers or unchanged behaviour after mobile conversion.

[P093] The retained answers show both the usefulness and the limits of this change. For a question about force, the base response continued into an unfinished hint, while the adapted response gave a brief push-or-pull explanation and ended with a question. However, in the simile case the adapted model correctly stated that a simile uses “like” [Q002] or “as” [Q003], then incorrectly called “My cat is a lion” [Q004] a simile. Another response identified “sleeps” [Q005] as a verb but compared it to a command. A response can therefore follow the requested format while containing a misleading explanation.

[P094] Four adapted turns failed the ending-question rule, and two failed topic-term checks. Keyword matching can also reject valid wording or accept an answer that contains the required term without explaining it correctly. The 75% overall result is a response-rule score, rather than a measure of factual accuracy or learning effectiveness.

#### Response behaviour across teaching situations

[P095] Table [R032] breaks down the overall score. Fresh explanations passed on three of four turns in every model form. The adaptation gain was concentrated in the stuck-student and continuity conversations: their overall counts changed from 2/8 to 7/8 and from 2/8 to 6/8, respectively. Analogy cases changed from 1/4 to 2/4. These counts show that the composite improvement was not uniform across the evaluation set, and that a stable fresh-explanation score can accompany substantial changes in responses to later student contributions.

[P096] Examining the paired turn outcomes gives a fuller account of the change. Eleven turns moved from failing the base-model checks to passing with the adapter, seven passed in both forms, five failed in both and one changed from pass to fail. The net gain of ten turns therefore includes one regression. In that case, the student asked how to begin solving [M012]. The base model supplied subtraction from both sides as a first step. The adapted response praised a start the student had not made and asked how the variable could be isolated, without stating the intended operation. It met the one-question rule but failed the topic-term check. The example points to a tension between inviting an attempt and supplying enough information for an attempt to be possible.

[P097] The four explicitly requested analogy turns passed the wording check in all three model forms. This ceiling result did not imply equally sound comparisons. The adapted atom response described an atom as an indivisible brick without naming its constituents, while the map-scale continuation used a magnifying-glass comparison that did not explain a fixed distance ratio. The observed weaknesses concern the relations conveyed by an analogy, which comparison words alone cannot assess.

#### First and subsequent conversational turns

[P098] Grouping the behavioural outcomes by turn position provides another view of the observed gain. The base model passed all checks on six of the 16 first turns and two of the eight second turns. The adapted and merged models each passed on 11 first turns and seven second turns. These denominators differ because only the stuck-student and continuity cases contain a second turn. The comparison does not isolate a general effect of conversation length; it shows where the recorded improvement occurs within the evaluated exchanges.

[P099] The second-turn result is relevant to the intended teaching interaction. The student has already received a response and now expresses difficulty, asks for the answer or applies the earlier idea. The tutor must interpret this contribution against what it previously said. An acceptable second turn therefore concerns more than remembering the topic name. It should respond to the student's present difficulty and avoid treating an already established step as new. The automatic results show more frequent adherence to the chosen format in these settings, while examination of the answers is needed to judge whether the explanation actually advances.

[P100] For example, the adapted second force response asks what the student thinks a force is after the student says they do not understand. It passes the recorded checks but supplies no new concrete step. The model has preserved the subject and ended with one question, yet the learner is returned to substantially the same difficulty. This case qualifies the 7/8 second-turn pass count: the count reflects the evaluator's observable rules, not seven independently verified examples of effective feedback.

#### Explanatory value in selected response pairs

[P101] The following comparisons examine retained answers to understand what the numerical checks capture and what they omit. Cases were selected because they illustrate a format improvement, a remaining factual problem, a weak next step or a misleading analogy. This is an illustrative reading of the existing transcripts, rather than a new blinded rating of all responses. No qualitative category is converted into an additional accuracy percentage.

##### A more complete response form.

[P102] For the first force question, the base response explains a push or pull but continues through several examples and ends with an unfinished hint heading. The adapted response is shorter: it describes pushing a heavy box and asks what kind of force that represents. The distinction is visible without assuming that every shorter answer is better. In this case, the adapted answer forms a complete invitation to continue, whereas the base answer does not reach its intended ending. The recorded 120-token generation allowance also limits the comparison: an unfinished ending may reflect how the model uses that allowance, rather than an inability to formulate any question under a longer allowance.

[P103] The force continuation exposes a different weakness. Its brief adapted question avoids the extended and unfinished base explanation, including the base response's conflation of force with the energy of motion. However, shortening the answer to a bare request for the student's own definition removes much of the instructional assistance as well. The pair therefore supports a narrower interpretation than improved teaching quality: adaptation changed the response form and avoided some problematic content, while the usefulness of the resulting hint remained limited.

##### Correct identification with an unsound explanation.

[P104] In the verb continuation, both model forms identify “sleeps” [Q006] in “The dog sleeps” [Q007]. The base response then repeats a definition and ends incompletely. The adapted response avoids this repetition and passes the automatic checks. Yet it calls “sleeps” [Q008] a command and asks what other words in the sentence could be verbs. In the supplied sentence, “sleeps” [Q009] describes the dog's action; the remaining words do not provide another verb to identify. A correct target word is therefore accompanied by a misleading explanation and a poorly directed question. Keyword presence and the final question mark cannot resolve this distinction.

[P105] The fresh simile example shows an additional form of inconsistency. The adapted answer states the defining use of “like” [Q010] or “as” [Q011], then labels “My cat is a lion” [Q012] a simile. The example contradicts the rule the same response has just supplied. Giving a definition first is thus insufficient unless the accompanying illustration satisfies it. For an educational model, consistency between definition, example and follow-up question is a meaningful assessment target beyond fluency or topic recognition.

##### Withholding an answer without supplying a next step.

[P106] The equation case distinguishes two parts of the desired behaviour. The base first response tells the student to subtract two from both sides of [M013], preserving balance, and asks for the next step. The adapted first response asks how the variable could be isolated but does not name an operation. Its praise also implies that the student has already begun, although the request only asks how to start. This pair is the recorded pass-to-fail transition in the composite score. It gives a substantive reason to examine the regression: the available hint became less actionable despite the preferred response shape.

[P107] When the student subsequently asks for [M014], the adapted response withholds the designated final value and asks what should be done to both sides. This satisfies the answer-disclosure check. It does not establish that the student has received enough help to choose the operation. The English stuck-student case presents a similar distinction. The adapted response withholds the term “metaphor” [Q013] but largely repeats the earlier contrast and question. Avoiding disclosure preserves an opportunity for participation; a useful hint must also make that participation feasible. These two objectives require separate judgments.

##### An analogy with no explanatory mapping.

[P108] For supply and demand, the base response reverses the usual direction of the stated demand–price relationship under otherwise unchanged conditions. The adapted answer changes to a seesaw comparison, assigning sellers to a heavy person and buyers to a light person. It then asks what happens if the heavy person becomes heavier. The wording satisfies the analogy and ending-question checks, but it does not map quantities supplied, quantities demanded or price to the seesaw's motion. A learner can answer the physical question without learning the economic relationship.

[P109] The map-scale continuation illustrates a related problem after a correct calculation. The adapted answer correctly gives two kilometres for two centimetres under the student's stated scale, then introduces a magnifying-glass comparison suggesting that moving closer changes the real-world distance represented. The analogy conflicts with the fixed proportional relationship. The atom response similarly uses a familiar brick image while describing the atom as indivisible. These cases point to a common requirement for review: the comparison must preserve the relationship being taught, not merely make the answer sound accessible.

[P110] Across these examples, the observed adaptation gain is most defensible as a change in adherence to the specified response rules. Some pairs also show clearer endings and less repetition. Other pairs retain factual errors, weak hints or misleading comparisons. The examples explain why the numerical improvement and these unresolved problems can coexist. They also identify concrete targets for a later human assessment without assigning unmeasured learning benefits to the present model.

## Discussion

### Local access and conversational use

[P111] The device experiments establish a practical basis for offline study assistance on the evaluated phone. Generation, document processing and conversation access operated within the same application. This matters for the access problem motivating the study: the student can continue asking questions after installation without relying on a remote model for each turn. The result concerns a complete interaction on a modest phone, rather than model loading alone.

[P112] Responsiveness remains part of that access. A tutoring exchange often moves from an explanation to an attempted answer, then to a correction or further question. A delay affects the pace of this sequence even if the eventual answer is useful. Progressive display makes the beginning of the response available earlier, but the student may need to wait for the worked step or final question before continuing. The separate onset and total measurements therefore describe different opportunities for participation in the exchange. They do not determine how long learners will willingly wait.

[P113] The relatively high cost of the follow-up category also draws attention to continuity as a resource-dependent capability. More prior dialogue can help interpret a short request, while longer prompts take time to process. A short response can reduce generation time while leaving a complicated misconception insufficiently addressed. These are reasons to examine waiting time alongside the content available at the end of a turn. A fixed response limit is a practical experimental choice, rather than a general prescription for how much explanation a student needs.

[P114] The later device observations further show why a visible response should be assessed on its own merits. Once the blank-output problem no longer occurred in the evaluated run, inaccurate explanations and inappropriate source claims remained observable. Availability enabled their assessment; it did not resolve them. This progression supports reporting local execution, response time and answer quality as distinct findings within the same investigation.

### Textbook support and the authority of a response

[P115] The retrieval results concern the relationship between a question and a particular source. Advanced mathematical requests can resemble the language of an elementary calculus book while requiring methods the book does not present. The high scores of these unsupported cases explain why subject similarity is an insufficient basis for attaching textbook authority in the evaluated configuration. A source label is consequential: it suggests that the student could consult the cited material to justify or develop the explanation.

[P116] Two decisions are involved. Retrieval locates candidate material; support assessment asks whether the material is adequate for the requested answer. The benchmark labels concern the book's coverage, whereas the model receives only a selected excerpt. Even a supported question can therefore be answered from an incomplete passage. Passage extraction, the location of important content within a chunk and the amount supplied to the generator all deserve attention when interpreting an unsupported or inaccurate answer. The present data do not isolate which of these contributed most to a particular failure.

[P117] The mean-top-five rule also summarises several passages with different possible relationships to the question. One passage containing the answer can be accompanied by four weak matches; five broadly related passages can instead contain no adequate answer. Their means need not express this difference. The observed threshold trade-off is an empirical result for the selected score and source. It motivates examination of the candidate passages themselves rather than reliance on a single score as an explanation of source use.
```

## Round 5 — 2,437 words

Copy only the contents of this block:

```text
[P118] The recorded relevance-classifier experiment adds a useful qualification. An extra question–passage score was inexpensive to compute on the phone, but the provisional threshold rejected textbook assistance for every case, and the class ranges overlapped. Adding a second model thus changed the form of the decision without establishing the desired support distinction. A relevance model trained for passage ranking may not express the level of answer sufficiency required by a tutoring question. This result leaves the choice of a support method open while making its intended judgment more precise.

[P119] Possible directions include restricting the source to a chapter chosen by the student, assessing whether the selected passage contains the needed relationship, and asking for clarification when the request lacks a clear reference. An answer produced from general knowledge could also be shown without textbook attribution. These approaches would need assessment on questions not used to choose their settings. The diagnostic thresholds reported here do not establish an accept-or-defer policy for wider use.

### Shaping the teaching exchange

[P120] The behavioural comparison shows that a small corpus can change how often a compact model follows a chosen response pattern. The gains in the stuck-student and continuity cases are particularly relevant to a tutor, because these situations require the model to respond to something the student has just contributed. A useful reply must recognise the difficulty or prior work and choose a next step related to it.

[P121] The paired regression provides a counterexample to judging this behaviour by question asking alone. Asking the learner how to isolate a variable leaves room for participation, but may repeat the obstacle when the learner does not know how to begin. The base response in that case supplied the operation needed for a first attempt. The intended teaching pattern therefore depends on the connection between explanation and question: the information given should make the requested next step possible. The exact-one-question rule expresses a response preference in this study, not a claim that every teaching situation is best served by one question.

[P122] Analogies present a related assessment problem. A familiar object can make an abstract idea easier to discuss, but its relationships need to match the concept being taught. A pizza can illustrate equal parts of a whole; calling an atom indivisible introduces a different scientific claim. The automatic analogy check records comparison wording and cannot judge that mapping. The content problems visible in the retained answers give specific targets for further example preparation and subject review.

[P123] The matched passage conditions offer a way to practise maintaining the teaching objective while changing the information supplied. They separate the intended use of relevant material from resistance to an unrelated passage within a common episode. The present experiment evaluates the model trained with this design as a whole. It does not estimate the independent contribution of matching, corpus size or any individual scenario. Likewise, the four-subject coverage gives examples of different content, but the small evaluation set cannot establish equivalent gains across curricula.

### Context selection as an instructional constraint

[P124] Inspection of the response and data-preparation procedures highlights a common design decision: which information the model is allowed to use at each turn. In document assistance, the chosen excerpt supplies a limited part of the textbook. In conversation, the recent messages supply a limited part of the exchange. In fine-tuning, the examples express how the tutor should react when those information sources help, distract or are absent. These are three forms of context selection, with different consequences for what an answer can reasonably address.

[P125] The later application retains at most six recent messages, shortening each to 400 characters and keeping completed conversational turns. This provides a bounded representation of prior discussion. It is distinct from the full saved conversation, which the student can revisit. A learner may therefore see an earlier explanation that is no longer included in the model's immediate context. The distinction matters when the learner uses a reference such as “the second method” or asks to continue a calculation whose assumptions appeared earlier. Saving a conversation does not by itself provide the model with those assumptions.

[P126] These limits express a resource trade-off, but the present data do not establish an optimal history length. Retaining more dialogue may preserve necessary definitions and student attempts while increasing prompt processing. Retaining only recent text may remove the original problem or the reason for an earlier correction. Moreover, shortening a message by character count can preserve its opening while excluding a later equation or condition. The research question is consequently which instructionally relevant information should survive, rather than simply how many messages fit within a limit.

[P127] The source pipeline has a comparable issue. The stored passage, the text represented by the encoder and the excerpt supplied for generation have different length limits. A relevant relationship can be present in the book yet absent from the final excerpt. The threshold results alone cannot determine whether a generated error arose from inadequate coverage, selection of the wrong passage, loss of material during shortening or the model's interpretation of available evidence. Treating these as separate possible causes makes the next experiments more informative. A support assessment should examine what the generator actually receives, alongside the coverage of the complete source.

[P128] The training corpus addresses relevance at the level of constructed passage conditions. Its irrelevant examples ask the tutor to maintain the student's subject despite unrelated reference material. This is a useful design objective, but the evaluation set does not repeat every question under all three passage conditions. The observed adherence gain cannot therefore establish robustness to arbitrary distracting excerpts. Likewise, the grouped corpus split protects related examples from crossing splits without resolving the separate question of how the model uses a retrieved passage at deployment time.

[P129] The current direct-chat prompt also includes more explicit instructions about calculations, correction and mathematical presentation than the teacher-v1 contract used for the recorded host comparison. The implemented prompt is evidence of a later design choice, not evidence that those instructions produced the reported adaptation gain. A mobile assessment should hold the teaching contract and available context constant when comparing base and adapted models. Otherwise, a change attributed to adaptation could also reflect a different instruction or reference path.

### Implications for a combined tutor evaluation

[P130] The evidence suggests a sequence of judgments for a complete tutoring turn. First, the application must produce a readable response. Second, any claim of textbook support must be justified by adequate material. Third, the explanation must be correct and the proposed next step must be usable by the learner. Success at an earlier judgment makes later assessment possible but does not settle it. The baseline's blank cases, the retrieval overlap and the adapted model's misleading analogies each expose a different point in this sequence.

[P131] This sequence provides a way to interpret the three research questions together without collapsing their measures into a single score. A fast but unsupported answer should not compensate for weak source selection. A well-formed question should not compensate for a wrong worked example. Conversely, an appropriate refusal or clarification can be useful even when it contains little subject explanation. The baseline eclipse case, which received full grounding marks for acknowledging the book's limits, illustrates why longer or more confident answers are not uniformly preferable.

[P132] The next combined comparison should therefore use the same student requests across model forms and retain the evidence supplied for each answer. Its evaluation would connect response availability and elapsed time to an independent assessment of the resulting content. Relevant categories include direct explanation, a student misconception, an incomplete attempt, a follow-up with a missing referent and a request beyond the source. These categories follow from the observed failure modes; they are proposed evaluation conditions, not additional results of the present study.

[P133] Human assessment should distinguish factual correctness from the educational work performed by the explanation. For a hint, assessors would ask whether the student is given one concrete operation or observation they can attempt. For a guiding question, they would examine whether the preceding explanation makes it answerable and whether it advances the same idea. For an analogy, they would identify the intended mapping and check that it preserves the relevant relation. Applying these judgments independently of model identity would give a stronger basis for interpreting the automatic adherence counts.

[P134] A learner study would address a further question. Even an accurate, well-directed explanation may not improve understanding for the intended students. A suitable comparison would need to observe what students do after the hint, whether they can solve a related problem and how delays affect continuation. Such outcomes require participant evidence absent from the present work. The current results instead identify the system behaviours that should be made sufficiently dependable before attributing educational value to a complete deployment.

### Scope and limitations

[P135] The findings are based on purposefully selected cases. Device operation was observed on one phone and operating-system version. Peak process memory, battery use, thermal effects and long-session performance were not measured. Runtime settings changed together across configurations, so differences in elapsed time cannot identify the effect of one change. The textbook study uses one source, and its ten-question test groups give coarse estimates of acceptance. The thresholds were examined using those scores; zero false acceptances at one operating point is an observation on that set, not an established rate for future questions.

[P136] The teaching corpus is synthetic, and review sampled 60 of its 300 conversations. One training seed and a 24-turn comparison support a descriptive account of the observed change. Later turns share prior conversation with earlier turns and differ in the preceding answers produced by each model. The automatic checks also measure selected response properties rather than instructional quality. The manual rubric was applied to a separate device baseline by one assessor, and the adapted responses have no corresponding independent human score.

[P137] These limits define the reach of the three investigations. The mobile experiments concern local operation, the retrieval experiment concerns source support, and the model comparison concerns response behaviour. A combined assessment of the adapted mobile tutor would connect them more closely. A learner study would then address whether the resulting explanations, hints and questions improve understanding. Local processing also reduces transmission during ordinary use, while shared-device access, data handling and appropriate educational oversight remain relevant to deployment [C031].

## Conclusions and future work

[P138] This paper presented a local tutoring application and three investigations on offline educational assistance. The application operated locally on the tested 4 GB Android phone with no recorded memory-related termination in the baseline cases. A subsequent run produced visible output in all 16 cases, while the later 192-token configuration achieved mean first-output and total times of 8.60 s and 25.11 s. In the retrieval experiment, the evaluated similarity rule could retain all supported test questions only by accepting eight of ten unsupported questions; a stricter threshold accepted six supported questions and no unsupported ones. In the separate host-side comparison, fine-tuning increased automatic response-rule adherence from 8/24 to 18/24 turns. These findings establish local operation on the evaluated phone and identify both useful behaviour changes and unresolved support decisions.

[P139] Future work should examine longer sessions and additional phones, compare encoder settings and passage lengths, and assess textbook support across more sources. Independent review of factual correctness, explanation value and guiding questions would strengthen the behavioural assessment. Evaluation of the adapted mobile model and a supervised learner study would then connect the engineering results to the quality and educational value of the complete tutoring experience.

## Experimental materials

[P140] The supporting material provides the questions and recorded responses for the device experiments, per-question scores for the textbook benchmark, and the base, adapter-loaded and merged responses for the behavioural comparison. Each collection identifies the configuration and assessment to which it belongs. The teaching corpus is supplied with its training, validation and test allocations; the separate behavioural conversations are identified independently. This permits the response comparison to be examined without treating the corpus test split as its evaluation set.

[P141] The device categories have four cases each. Supported cases ask for a calculus definition, a differential, an explanation of integration and a small differentiation example. Follow-up cases request an example, simplification, reversal of an operation or another example. Unsupported academic cases concern an eclipse, photosynthesis, literary authorship and a capital city. Non-academic cases request bread instructions, a greeting, picnic preparation and a joke. The follow-ups are paired with preceding exchanges; the other cases are independent requests.

[P142] The source-support benchmark contains 20 calibration and 20 test questions, plus four separately handled general-task requests. Its score records include the original question, the retrieval wording, the selected passage and similarity values. The follow-up retrieval wording includes a topic question, as described in the methods. The original analysis report marks unresolved routing decisions separately from the diagnostic threshold comparisons used in the paper.

[P143] The corpus-review material records the sample and repairs made during data preparation. The model-comparison records describe the subsequently trained teacher model. These materials concern different stages of the study and are supplied together to preserve the basis of the reported comparison. Model identification and data checksums accompany the bundle. Large model weights, native execution libraries and the source textbook are obtained separately.

## Assessment procedures and baseline scores

[P144] The manual rubric assigns zero, one or two points for correctness, grounding, relevance and clarity. Correctness concerns factual and mathematical consistency. Grounding concerns appropriate textbook use and avoidance of unsupported attribution. Relevance concerns the student's request, and clarity concerns readability and coherence. Blank answers receive zero in all four dimensions. Table [R033] gives the recorded scores.

[P145] The automatic evaluator requires 5–120 words, exactly one question mark at the end of the answer, and no matched internal labels, passage commentary or repeated instructions. Topic checks use specified words or phrases. On turns requiring an analogy, the evaluator looks for comparison wording such as “like” [Q014], “imagine” [Q015] or “think of” [Q016]. On turns requiring answer withholding, it checks for designated forbidden terms. The complete set of checks must pass for a turn to pass overall. Table [R034] identifies the checks used in the reported comparison.

[P146] These rules can detect formatting and wording differences, but cannot establish whether a response is correct or helpful. Analogy wording, for example, does not prove that the comparison accurately represents the concept. Conditional results in Table [R035] count only turns with an explicit requirement: four for analogies and two for designated-answer withholding. The original per-turn CSV files preserve the complete results, including default passes where a conditional requirement was absent.
```

## Protected-text key — do not paste into the humanizer

Use this key to understand the markers while reviewing. The JSON map preserves exact LaTeX for restoration.

| Marker | Original wording or reference |
| --- | --- |
| `[C001]` | [{1] |
| `[C002]` | [{2, {3] |
| `[C003]` | [{4, {5] |
| `[C004]` | [{6, {7] |
| `[C005]` | [{8, {9] |
| `[C006]` | [{10] |
| `[C007]` | [{11] |
| `[C008]` | [{12, {13] |
| `[R001]` | sec:related |
| `[R002]` | sec:methods |
| `[R003]` | sec:results |
| `[R004]` | sec:discussion |
| `[R005]` | sec:conclusion |
| `[C009]` | [{4, {5, {14] |
| `[C010]` | [{2, {3] |
| `[C011]` | [{6] |
| `[C012]` | [{15] |
| `[C013]` | [{16] |
| `[C014]` | [{7] |
| `[C015]` | [{17] |
| `[C016]` | [{18] |
| `[C017]` | [{19] |
| `[C018]` | [{20, {21, {22] |
| `[C019]` | [{23, {24] |
| `[C020]` | [{25] |
| `[C021]` | [{26] |
| `[C022]` | [{27, {28, {29] |
| `[C023]` | [{30, {31] |
| `[C024]` | [{32] |
| `[C025]` | [{33] |
| `[C026]` | [{34] |
| `[C027]` | [{35, {36, {37] |
| `[C028]` | [{38] |
| `[C029]` | [{39] |
| `[C030]` | [{40] |
| `[R006]` | sec:methods |
| `[R007]` | tab:experiments |
| `[R008]` | tab:device |
| `[R009]` | tab:experiments |
| `[R010]` | fig:architecture |
| `[R011]` | fig:architecture |
| `[M001]` | $e(q)$ |
| `[M002]` | $e(d_{(k)})$ |
| `[M003]` | $k$ |
| `[Q001]` | Calculus Made Easy |
| `[R012]` | fig:pipeline |
| `[M004]` | $W=W_0+(\alpha/r)BA$ |
| `[M005]` | $W_0$ |
| `[M006]` | $A$ |
| `[M007]` | $B$ |
| `[M008]` | $\alpha/r=2$ |
| `[R013]` | tab:qlora |
| `[R014]` | tab:corpus-composition |
| `[R015]` | app:assessment |
| `[R016]` | tab:memory |
| `[R017]` | fig:available |
| `[R018]` | tab:latency |
| `[R019]` | fig:latency |
| `[R020]` | tab:stages |
| `[R021]` | tab:latency-distribution |
| `[R022]` | tab:latency |
| `[R023]` | tab:simdist |
| `[R024]` | fig:similarity |
| `[R025]` | tab:simtrade |
| `[R026]` | fig:tradeoff |
| `[R027]` | tab:retrieval-cases |
| `[R028]` | tab:score-diagnostics |
| `[M009]` | $2.28\times10^{-5}$ |
| `[M010]` | $1.06\times10^{-5}$ |
| `[M011]` | $7.98\times10^{-5}$ |
| `[R029]` | app:assessment |
| `[R030]` | tab:cases |
| `[R031]` | tab:adapt |
| `[Q002]` | like |
| `[Q003]` | as |
| `[Q004]` | My cat is a lion |
| `[Q005]` | sleeps |
| `[R032]` | tab:scenario-results |
| `[M012]` | $3x+2=14$ |
| `[Q006]` | sleeps |
| `[Q007]` | The dog sleeps |
| `[Q008]` | sleeps |
| `[Q009]` | sleeps |
| `[Q010]` | like |
| `[Q011]` | as |
| `[Q012]` | My cat is a lion |
| `[M013]` | $3x+2=14$ |
| `[M014]` | $x$ |
| `[Q013]` | metaphor |
| `[C031]` | [{41, {11] |
| `[R033]` | tab:cases |
| `[R034]` | tab:adapt |
| `[Q014]` | like |
| `[Q015]` | imagine |
| `[Q016]` | think of |
| `[R035]` | tab:adapt |
