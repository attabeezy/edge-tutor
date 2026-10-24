# Humanized and paraphrased manuscript

Processed through Clever Humanizer in two passes: AI Humanizer (Clear & Structured), followed by AI Paraphraser (Formal, Medium strength, Same length). Reviewed against the supplied text to correct identified changes in meaning. All 146 paragraph IDs and all protected markers are retained. Citation, mathematics and cross-reference markers remain placeholders, as in the source.

## Abstract

[P001] Where internet access is restricted, tutoring assistants that depend on the cloud may become unusable. This paper presents an Android tutoring application that generates responses and processes textbooks directly on the phone. It employs a 0.8-billion-parameter language model, retrieves relevant passages and applies low-rank fine-tuning to teaching responses. Three investigations examine device operation, textbook support and response behaviour. On a 4 GB Android phone, the application ran locally without any recorded memory-related termination across 16 baseline cases. The estimated deployment size was 569.1 MB; Android reported 725–977 MB of available system memory during these cases. A subsequent run with internal reasoning disabled produced visible answers across all 16 cases, with a median first-output delay of 12.44 s. A 192-token run recorded mean first-output and total times of 8.60 s and 25.11 s. In the retrieval experiment, similarity scores overlapped for textbook-supported and unsupported questions. A threshold retaining all ten supported test questions accepted eight of ten unsupported ones; a stricter threshold accepted six supported questions and no unsupported ones. Separately, fine-tuning on the training portion of a 300-conversation corpus improved automatic response-rule adherence from 8/24 to 18/24 turns in a computer-based evaluation. These results demonstrate local operation of the application on the tested phone, identify limits of the evaluated similarity rule and show that adherence to the chosen teaching form is increased. Learning outcomes were not measured.

## Introduction

[P002] Individual tutoring allows students to pose questions, obtain feedback and advance at their own pace. Bloom’s two-sigma problem drew attention to the benefit of one-to-one tutoring [C001]. Later reviews found that the benefit of human and computer-based tutoring varies with the subject, teaching approach and comparison [C002]. Traditional intelligent tutoring systems deliver exercises and feedback within a subject, yet extending the content demands considerable authoring [C003]. Language models are able to answer questions in ordinary language and explain material without pre-written dialogues [C004].

[P003] Numerous conversational assistants depend on remote servers. Their use consequently requires an internet connection, and questions and study material may be transmitted to an external service. Disparities in internet accessibility and cost continue to be salient issues within Sub-Saharan Africa [C005]. Mobile phones already provide access to information and services across the region [C006]. Running a tutoring model on a phone could broaden this access to study support in situations where connectivity is not available. Processing data locally likewise limits the transmission of learner data, though safeguarding stored data and suitable oversight continue to be required [C007].

[P004] Moving the model onto the phone gives rise to three practical challenges. First, the application needs to function within the phone's memory and processing constraints while producing responses in a timely manner. Second, textbook search needs to locate useful information without treating every comparable passage as evidence for an answer. Third, the model ought to assist a student in reasoning through a question rather than habitually supplying a complete solution. These challenges pertain to distinct elements of the system and call for different kinds of evaluation. They also shape how useful a response proves in practice: a locally generated answer may arrive too late for an ongoing exchange, a related textbook passage may lend authority to an incorrect explanation, and a terse question may offer little assistance to a student who has already indicated difficulty. Consequently, the research problem addresses both whether an answer is available and the conditions under which it can serve as study assistance.

[P005] This paper presents an offline Android tutoring application. It integrates a compact language model, local textbook processing, stored conversations and responses that are displayed progressively. A teaching corpus was additionally created to fine-tune the model toward brief explanations or useful hints followed by a single guiding question. This response pattern was chosen to encourage continued student participation, drawing on research concerning self-explanation and the function of instructional presentation [C008]. The pattern establishes the scope of each response: explain sufficiently to enable the next step, then invite the student to attempt it. For an initial question, the next step may involve identifying an example; for an incorrect answer, reconsidering the relationship that generated the error; and for a follow-up, applying an idea introduced earlier. The study investigates whether the model consistently produces this pattern; its influence on learning lies beyond the scope of the present evaluation.

[P006] The contributions of this work are as follows:

[P007] - The development of an offline Android application and measurements of its operation on a phone with 4 GB of installed memory.

[P008] - An experiment that investigates whether scores of passage similarity can differentiate questions supported by the textbook from those that are not supported.

[P009] - A design based on matched teaching data, together with a host-side comparison of response behaviour prior to and following low-rank fine-tuning.

[P010] Three research questions direct this study. RQ1 inquires whether the application is able to function locally on the chosen phone and which response times are recorded. RQ2 inquires how effectively the evaluated similarity rule detects support from the textbook. RQ3 inquires whether targeted fine-tuning enhances adherence to the selected response rules. The experiments were carried out during system development and address these questions individually. Their results characterise the configurations that underwent testing. Considered collectively, they investigate the availability, source support and response behaviour of an offline tutoring approach.

[P011] The rest of the paper is structured in the following manner. Section [R001] examines related work. Section [R002] outlines the application, the teaching data and the experimental procedures. Section [R003] reports the results, which is then followed by a discussion in Section [R004]. Section [R005] provides the conclusion of the paper and points to future work.

## Related work

### Intelligent tutoring and educational language models

[P012] Intelligent tutoring systems merge domain knowledge with techniques for interpreting student responses and choosing feedback. Cognitive Tutors rely on models of the steps within a problem solution, whereas AutoTutor delivers instruction via dialogue [C009]. Reviews document learning benefits but likewise indicate that outcomes differ according to the design and evaluation of each system [C010]. These findings provide a foundation for distinguishing a system's intended teaching approach from its impact on students. Within a subject-specific tutor, feedback may be tied to a recognized solution step or to a representation of a typical error. An open conversational model enjoys greater latitude in its responses, yet it must infer, from the exchange, which facet of the student's reasoning requires attention. The transition from authored exercises to generated dialogue thus alters both the scope of questions that a system can handle and the manner in which its feedback is assessed.

[P013] Language models are capable of producing explanations, examples and feedback across a wide array of topics. Kasneci et al. [C011] examine opportunities and risks in the form of inaccurate answers and excessive trust. Demszky et al. [C012] consider how AI can support the study and enhancement of instruction. In work on pedagogical alignment, teaching behaviours are rendered explicit as training targets [C013]. MathDial supplies tutoring dialogues centred on reasoning and guidance [C014], whereas SocraticLM investigates generated teaching conversations [C015]. Tutor CoPilot investigates model assistance provided to human tutors [C016]. The tutor proposed here draws on interest in guided responses, subject to the further constraint that ordinary student interaction should occur on the phone.

[P014] These studies concern distinct roles for language models in education. The dialogue corpus supplies examples of teaching exchanges; the aligned model derives a response approach from those examples; assistance to a human tutor introduces another person between a suggestion and its use with a learner. The work presented here investigates direct model responses within a mobile application. Comparison thus centres on the methodology: which behaviours are specified, how examples convey these, and what is actually observed in evaluation. An assessment at the level of responses can detect changes in explanation format or in question asking, whereas a learner study addresses a different outcome. This study takes the former as its basis for examining a compact model.

### Language models on mobile devices

[P015] Local inference lessens dependence on remote services but imposes demands on the device's memory, processing and energy. Qu et al. [C017] review these trade-offs for mobile language models. Earlier work on MobileNet architectures and TinyML benchmarks established the importance of evaluating accuracy alongside resource use [C018]. Language generation introduces a further consideration: since the model reads the prompt and then starts emitting output tokens, both context length and response length add to the waiting time.

[P016] The MNN framework permits efficient execution of neural networks, and its language-model extension permits deployment on mobile devices [C019]. The application employs the runtime for Qwen3.5-0.8B [C020]. ONNX Runtime carries out execution of the separate text encoder [C021]. The present device experiment assesses these components within an Android application, encompassing response display, document processing and conversation storage.

[P017] The resource question also differs from the one posed by a fixed-output classifier. In a classification task the output space is defined, whereas the conversational model keeps generating until it arrives at an output bound or stopping condition. Two questions put to the same model may exhibit markedly different elapsed times. Bounded responses and recent dialogue offer a means of limiting this variation, yet they likewise constrain the amount of explanation and past context that is available. Mobile tutoring brings this trade-off into the interaction: the content of a turn helps determine the cost of producing it.

### Textbook retrieval and answer support

[P018] Retrieval-augmented generation supplies selected source material to a language model [C022]. Dense retrieval encodes questions and passages as vectors and compares them in order to identify related text [C023]. Arctic Embed offers compact models for this purpose [C024]. A local index permits the source text and representations to remain on the phone.

[P019] A high similarity score indicates related material, yet it does not imply that a passage answers the question. Work on fact verification likewise distinguishes evidence retrieval from the judgment that the evidence supports a claim [C025]. The retrieval experiment reported in this paper examines this distinction in the case of a calculus textbook. It relies on exact comparison against 141 passage vectors. Approximate search methods such as HNSW are directed at larger collections [C026]; the index evaluated here does not call for such a structure.

[P020] The degree of support provided by textbooks is more limited than the relevance of the subject matter. It is possible for a passage to deal with calculus while failing to include the specific theorem, procedure, or level of detail that was requested. By contrast, a brief follow-up may receive strong textbook support even when its wording conveys minimal subject information. This circumstance renders textbook assistance a valuable context for investigating what a similarity score actually signifies. The book establishes a boundary for a source, the question articulates a need for information, and the chosen passage constitutes the material accessible to the generator. Assessment needs to take these relationships into consideration instead of presuming that a highly ranked passage satisfies all of them.

### Model compression and low-rank fine-tuning

[P021] Quantization decreases the quantity of bits required to store model weights. Approaches including GPTQ, AWQ, and half-quadratic quantization provide various means of shrinking model size while constraining alterations to outputs [C027]. Mixed-precision techniques additionally address the effect that exceptionally large values have on inference [C028]. Storing weights in four bits is advantageous for mobile deployment, though runtime memory also encompasses intermediate values and other components of the application.

[P022] Low-rank adaptation (LoRA) trains compact updates while holding the original model weights fixed [C029]. Quantized low-rank training achieves a further reduction in training memory [C030]. Consequently, targeted fine-tuning becomes practicable under constrained computing resources. The learned updates are able to be merged into the model prior to deployment. The tutor that is proposed employs HQQ-based four-bit training and export; its training configurations are specified in Section [R006]. The behavioural experiment draws a comparison among the base model, the model equipped with its adapter, and the merged model.

[P023] The difference between acquiring response behaviour and acquiring subject content is pertinent to a small teaching corpus. Illustrations can show how to rectify a misconception, supply a hint, or sustain a discussion. Nevertheless, they are unable to encompass every factual relationship that the model might employ in an answer. Consequently, the base model's prior knowledge, together with the reference material supplied, continues to be of importance. The comparison conducted here investigates whether fine-tuning influences observable patterns of response, whereas an examination of the answers considers the points at which these remain accompanied by errors in content.

### Position of the study

[P024] The studies reviewed supply the teaching approach, mobile implementation, retrieval and fine-tuning that the proposed tutor employs. This work applies those methods to an offline tutoring project and examines three practical questions that emerge during development. Its contribution lies in an application and the experimental findings derived from it, rather than in new language-model or retrieval algorithms. Device measurements concern local operation, the retrieval experiment considers a textbook-support rule, and the fine-tuning comparison assesses adherence to response rules. This separation thus brings into relief both the favorable results and the limitations of each method.

## System and methods

### Study design and experimental setting

[P025] The study adopted an iterative development process. Device experiments investigated local operation and response time; a retrieval experiment investigated textbook support, and a host-side model comparison investigated teaching response rules. Table [R007] provides a summary of the data and measures for each research question. No students were recruited, and the study did not assess examination performance or changes in understanding.

[P026] The mobile application was designed for phones with 4 GB of installed memory and CPU-based generation. Table [R008] describes the evaluation phone. Installed memory identifies the device employed; it is distinct from the memory that the application consumes. The cases were selected in order to examine supported questions, follow-up dialogue, unsupported academic questions and non-academic requests. They were chosen so as to expose differing demands on the tutor. A direct textbook question tests explanation with a source, a follow-up tests the interpretation of preceding dialogue, and an unsupported request tests whether the response respects the limits of the source. Requests that fall outside the academic domain assess behaviour in cases where the conversation departs from the study material. This case design permits the failure of a single function to be analysed without classifying all unsuccessful responses as the same category of error.

### Research constructs and comparison logic

[P027] The study differentiates three properties of a local tutor: the capacity to generate an accessible response, the adequacy of the source selected, and the instructional form that the response takes. These properties are interconnected, yet each demands a different form of evidence. A response may be produced promptly and nonetheless be incorrect; a textbook may address a topic, yet the excerpt chosen may fail to include an explanation required for a specific question. An answer may close with a guiding question while leaving the student without adequate information to attempt it. Consequently, the experimental design treats each property as a separate object of assessment, prior to examining their implications for the tutor as a whole.

[P028] With respect to device operation, the unit of observation is a recorded response to a single selected request. Completion time indicates how long the application worked on that request; visible output indicates whether that work yielded material the student could read. A blank response therefore constitutes an unsuccessful interaction, even where the process finished without an error. Its total elapsed time remains meaningful, but a time to first visible text does not exist. The subsequent device configurations represent successive observations of the system rather than controlled interventions on a single variable. This distinction allows progress during development to be described without construing a change in elapsed time as an isolated treatment effect.

[P029] With respect to source support, the unit is a question assessed against the selected book. The target judgment concerns whether the book supplies sufficient material to answer the question at the requested level. Sharing a subject, term or equation constitutes weaker evidence than containing the relationship about which the student asks. A request for a definition, a worked calculation and a proof may therefore demand different evidence, even when they concern the same mathematical object. The supported and unsupported labels of the benchmark reflect this source-level distinction. They do not classify the intrinsic difficulty of a question, nor the knowledge available in the language model.

[P030] With respect to teaching behaviour, the unit of analysis is an assistant turn occurring within a designated conversation. The intended response comprises an explanation or a manageable hint, together with an invitation to proceed to the next turn. The automated checks render operational certain features of this target. They afford consistent comparison between the stored base responses and the adapted responses, while the correctness of an explanation and the value of a question remain open to textual examination. Subsequent turns are construed as components of conversations: each model will possess its own preceding response, so that matched student requests need not entail identical preceding contexts.

[P031] These definitions likewise delimit the combined claim. The three experiments investigate complementary requirements of educational assistance, yet they do not constitute a single end-to-end trial of the adapted mobile tutor. Their combined value lies in identifying where each requirement is satisfied and where the next evaluation point must be situated. Table [R009] should therefore be read as a map of evidence rather than as three interchangeable measures of tutoring success.

### Application design and local execution

[P032] The application facilitates conversation and access to locally supplied textbooks on Android 10 or later. Figure [R010] presents the primary components. Following installation, response generation and document processing occur on the phone, whereas model preparation and fine-tuning proceed separately. For textbook assistance, a student selects a document and poses a question within the chat. The selected source will provide possible reference material, while the recent exchange provides the conversational setting. A student can now continue discussing a concept without restating the entire question in every turn.

[P033] The application was employed to examine a combination of demands that a model-only benchmark would not capture. The phone must interpret the question and prepare and display the response while having access to the source and the conversation. The phone's 4 GB of installed memory is shared with Android and other activity. The resource profile was chosen in order to examine whether useful components could operate under this condition, rather than to prepare a model for a high-end device.

[P034] Qwen3.5-0.8B is executed via MNN with four-bit weights. Arctic Embed XS is executed via ONNX Runtime in order to encode questions and textbook passages. Conversations, document information, and timing records are stored locally by the application. Storing a conversation and supplying it to the model constitute distinct operations: the subsequent chat configuration incorporates a maximum of six recent messages subject to length constraints, whereas the complete stored record remains accessible to the user. The generation state is reinitialized between separate exchanges.

[P035] The response path was modified over the course of development. Within the document-assisted configuration, a chosen textbook passage was provided alongside the question by the application. The subsequent direct chat configuration provided recent dialogue in the absence of a retrieved passage; document processing nonetheless remained accessible. The dashed connection in Fig. [R011] denotes this distinction. Every experiment is documented together with the response path responsible for its data.

[P036] The interface renders output as it is produced and permits the user to halt a response. Responses were inspected with respect to visible output and completion. In certain early runs, the output budget was allocated to internal reasoning without any displayed answer text being generated. In subsequent runs, this reasoning mode was disabled at the point of generation. A distinct display filter eliminates any residual reasoning text.

[P037] Responses are rendered progressively, mathematical notation included. Progressive rendering enables the student to commence reading before the whole turn has been generated. Consequently, the first visible text may constitute an opening phrase rather than the informative portion of an explanation. For this reason, response onset and completion were quantified independently. Mathematical presentation was regarded as a reading aid; it did not serve to verify the reasoning or calculations contained in a response.

### Document processing and passage search

[P038] Through the Android document interface, a student imports a PDF. Locally, the application extracts the text and partitions it into passages of no more than 400 words, with a 50-word overlap and paragraph-aware boundaries. For each document, a separate index is stored. Arctic Embed XS generates 384-dimensional vectors by means of an eight-bit ONNX model. When a query is submitted, the application adds the encoder's query prefix, encodes the question, and then compares the resulting vector against every passage vector of the chosen document.

[P039] In the evaluated implementation, the maximum input length is 128 subword tokens, and mean pooling is applied over unmasked token representations, followed by L2 normalisation. Consequently, a lengthy passage may be represented solely by its initial tokens. These constitute implementation choices within the tested pipeline; their individual effects were not measured separately. The findings pertain to this configuration and not to all Arctic Embed or dense-retrieval systems.

[P040] The two text limits pertain to distinct aspects of the process. Chunk length governs the material retained as a candidate passage, whereas encoder length governs the extent to which that passage contributes to its vector. The 800-character limit then governs how much of the selected material reaches the generator. A definition situated near the end of a long chunk may therefore be stored yet contribute neither to its representation nor to the answer context. Paragraph-aware boundaries and overlap maintain a degree of continuity, but they do not ensure that a complete worked example or derivation is available. For a mathematical source, these choices are of particular interest: prose, symbols and intermediate steps may each carry different portions of an explanation.

[P041] The calculus index comprises 141 passages. Search results are ranked according to cosine similarity. In the document-assisted runs, five candidates were taken into account, and a single passage, restricted to 800 characters, was provided to the generator. The support experiment relies on the mean similarity of the five highest-ranked passages:

[P042] where [M001] denotes the normalised question vector and [M002] denotes the vector of the passage ranked at position [M003]. A threshold admits questions whose scores attain or surpass the chosen value.

[P043] The source employed for the retrieval experiment was "Calculus Made Easy" [Q001]. Its combination of explanations, worked examples and mathematical notation enables the experiment to investigate questions concerning meanings, procedures and relations among operations. A question is designated supported when the book provides sufficient material for answering it. This label pertains to the source's coverage and not to any assertion that the highest-ranked passage constitutes the best explanation.

[P044] The unsupported set comprises advanced mathematical requests that exceed the book's treatment, questions drawn from other subjects, and everyday requests. Illustrative instances include the divergence theorem, a Laplace-transform calculation, photosynthesis and picnic preparation. This diversity permits examination of both manifest differences in subject matter and questions that share mathematical language with the source. An absence of textbook support does not entail that the question is meaningless or unanswerable elsewhere.

[P045] Two test questions are brief follow-ups. For retrieval, each of these was paired with its preceding topic question. Accordingly, a request for another example was searched together with a question on differentiation, and a request concerning the reversal of an operation was searched together with a question on integration. The experiment thus provided the missing topic information; it did not evaluate an automatic method for inferring the topic from an unrestricted conversation.

[P046] The benchmark comprises 12 supported and 8 unsupported calibration questions, followed by 10 supported and 10 unsupported test questions. Four further general-task requests are addressed by a separate bypass rule. The calibration set informed the initial threshold analysis. The two operating points reported in the results were examined using the test scores and are consequently diagnostic comparisons rather than independently validated deployment thresholds. Supported acceptance refers to the proportion of supported questions accepted by a threshold; unsupported acceptance refers to the proportion of unsupported questions incorrectly accepted as supported. The two proportions are reported jointly because a threshold can appear successful either by accepting nearly everything or by rejecting nearly everything. Given that each test group contains ten questions, a single altered decision changes the corresponding proportion by ten percentage points.

[P047] An additional recorded device experiment investigated a compact relevance classifier that was applied to the question together with the top retrieved passage. In this experiment, a quantized TinyBERT-L2 MS MARCO model was employed with a provisional score threshold of 0.5. Its purpose was to determine whether an additional question-passage score could enhance source selection at a minor processing cost. A relevance classifier does not automatically constitute a test of factual support; consequently, its routing outcomes and measured cost were evaluated separately. This configuration employed the same 16-case device suite together with a 192-token generation limit.

### Teaching data and model fine-tuning

[P048] The teaching target consists of a short explanation or useful hint, followed by a single guiding question. Responses ought to remain on topic, correct mistaken ideas, and provide a manageable next step when a student is stuck. Relevant textbook material should inform the answer, whereas irrelevant material should not divert it. Figure [R012] outlines data preparation and model fine-tuning.

[P049] The corpus comprises 300 conversations, grouped into 100 matched sets of three. Each set keeps the topic and student situation constant while varying the supplied material: a relevant passage, an irrelevant passage, or no passage. The four subjects are Mathematics, Integrated Science, English and Social Studies. Five scenarios address fresh explanations, helpful analogies, misconception correction, assistance when stuck, and continuity across turns. There are 15 conversations within each of the 20 subject-scenario combinations. This design renders response behaviour under different passage conditions an explicit component of the training data.

[P050] Matching the three conditions keeps the instructional problem constant. For instance, a place-value conversation can ask what the digit four means in 423 while varying the accompanying passage. When relevant material is provided, the explanation can draw on the hundreds position. When the material is unrelated, the conversation ought to remain focused on place value. In the absence of a passage, the model is required to explain the same idea by drawing on its own knowledge. The contrast intended concerns the use of the reference, rather than a shift in subject or in student difficulty. Retaining all three versions within a single split prevents one version of an episode from being placed in training while another is placed in the corpus test set.

[P051] The five scenarios provide the corpus with a teaching structure. New explanations serve to introduce a concept. Analogy cases ask the tutor to render the concept easier to picture. Misconception cases call for a correction tied to the proposal made by the student. Stuck-student cases call for an actionable hint despite pressure to supply the answer. Continuity cases require that later responses follow the exchange already established. Every subject supplies examples of each scenario, so that no scenario is bound to a single subject.

[P052] Language models produced candidate conversations from topic plans. Automatic checks inspected structure, response length and the ending-question rule. A language-model review inspected factual content, teaching value, analogies and passage use. Examples in which problems were identified were repaired and then re-reviewed. Human review sampled one complete group from every subject-scenario combination, yielding 60 records. Five records required repairs for problems that included invented prior student context, a misleading fraction analogy, an energy-creation claim and explicit passage commentary. Following repair, the affected records passed focused review. This review covered every subject and scenario, though it was not intended to assess every conversation. The repairs addressed content that surface checks had permitted: a reply could satisfy the required length and final question while asserting that a student had already completed work, or while employing an analogy that distorted the concept. The review consequently considered how the student's contribution, the explanation, and the subsequent question were related. The objective was to enhance the examples employed for fine-tuning, rather than to presume that the reviewed sample constituted an exhaustive factual audit of the corpus.

[P053] The corpus was partitioned into 240 training, 30 validation, and 30 test conversations, with each matched set kept within a single split. The model was updated using only the 240 training conversations. The 30-conversation test split is separate from the distinct 16-conversation evaluation file employed for the behavioural results reported in this paper. Those 16 conversations were withheld from training and comprise 24 assistant turns. No aggregate response score is reported here for the 30-conversation corpus test split.

[P054] The separate behavioural set comprises four conversations within each subject. Fresh-explanation and analogy conversations each supply one assistant turn, whereas stuck-student and continuity conversations supply two apiece. Consequently, there are four fresh-explanation turns, four analogy turns, eight stuck-student turns, and eight continuity turns. The set encompasses relevant passages, irrelevant passages, and absent passages, yet it does not repeat every evaluation conversation across all three conditions. It examines selected teaching situations rather than every combination represented by the training-corpus design.

[P055] Fine-tuning was conducted using HQQ-based quantized low-rank training for one epoch. The base weights were held fixed, while the low-rank updates were learned with rank 8, scaling 16, and dropout 0.05. For an adapted weight matrix, [M004], where [M005] is the original matrix and [M006] and [M007] contain the learned updates. Here, [M008]. The documented training configuration is summarised in Table [R013]. Prior to four-bit mobile export, the adapter was merged into the base model.

#### Instructional contrasts and corpus composition

[P056] The matched corpus design renders the role of supplied information explicit. A passage that is relevant is designed to supply a useful fact or relation. A passage that is irrelevant serves to test whether the same student objective can still be upheld in the presence of a competing topic. The absent-passage condition calls for an explanation that omits that supplementary reference. The contrast pertains to the information furnished to the tutor; it does not suggest that all later student contributions or tutor utterances are identical across the three conversations. Every continuation is required to remain coherent with the turns that precede it in its own conversation.

[P057] The preparation procedure distinguishes between structural review and substantive review. Structural validation verifies whether a record can be used consistently: the dialogue contains the required roles, the response length falls within the permitted bounds, and the expected final question is present. The authoring and review criteria address a further concern: whether the explanation provides something the student can make use of. A definition, a corrected relationship, or a concrete first step can fulfil this; encouragement by itself cannot. In the case of an analogy, the criterion concerns the relationship preserved by the comparison, rather than the mere presence of a familiar object. With respect to continuity, the later turn ought to contribute progress that relates to the preceding exchange. The criteria characterise the intended examples; they are not independently measured properties of every response produced by a trained model.

[P058] A count of the supplied corpus yields 629 assistant turns in total, of which 504 belong to the training split (Table [R014]). The training responses have a median length of 34 whitespace-separated words, ranging from 10 to 90 words. Consequently, even though the permitted response interval extends as far as 120 words, the typical training example is considerably shorter. This distribution accords with the objective of short explanations. It follows that the present experiment furnishes little evidence regarding sustained derivations or extended feedback that would require several stages of explanation. The word counts describe the response text; they differ from the subword-token limits applied during training and generation.

[P059] All 100 concept identifiers appear in only one split. The training split comprises 60 conversations per subject and 48 per teaching scenario. Both the validation and test sets comprise six conversations per scenario, although the subject numbers vary between 6 and 9. A balanced set of conversations does not entail an equal balance of assistant turns: the three training passage conditions contain 165, 170 and 169 assistant turns, respectively. This discrepancy is explained by the differing number of continuations. Reporting both conversations and turns ensures that the size of the training material is not confused with the number of independent topics.

[P060] Grouping related records prior to allocating splits tackles a particular source of dependence. If one passage variant served for training while a different variant served for testing, a model might encounter nearly the same topic and initial question on both sides of the comparison. The grouped split circumvents that scenario. It does not guarantee conceptual novelty in an absolute sense: elementary subjects share language and ideas, and the base model may already be acquainted with them. In the same manner, excluding the separate behavioural questions addresses direct reuse of those questions rather than demonstrating that the model has never encountered similar educational material.

### Evaluation measures

[P061] The baseline device experiment comprises 16 cases: four textbook-supported questions, four follow-up questions, four unsupported academic questions and four non-academic requests. Each answer was manually scored from zero to two for correctness, grounding, relevance and clarity, yielding a maximum of 128 points. Grounding encompasses refraining from textbook attribution when the source does not support an answer. Blank outputs were assigned zero on all four dimensions. One assessment was documented, so the scores constitute descriptive judgments lacking inter-rater agreement.

[P062] Timing records differentiate prompt processing, output generation, first visible text and total elapsed time. Android-reported available system memory was documented separately from the deployment-size estimate. The latter sums model-file sizes and a 25 MB allowance for supporting components; it does not constitute a peak application-memory measurement. Subsequent device runs employed the same 16-case suite with revised prompts, routing or output limits. Several settings were altered across runs, so the timings characterize the tested configurations without isolating the effect of any single change.

[P063] The behavioural comparison applied the same evaluation conversations and response checks for the base, adapter-loaded and merged models. Generation was greedy, with internal reasoning disabled and a maximum of 120 new tokens. This token limit is distinct from the evaluator's length rule of 5--120 words. The evaluator verified one ending question, clean prose, no repeated instructions, topic terms, analogy wording where required and avoidance of designated final-answer terms. The student messages remained constant across all model forms. In conversations consisting of two turns, the second message was based on that model's own initial answer. Consequently, subsequent responses reflect both the present request and the exchange that the model itself generated. A turn was considered passed overall only if every applicable check was satisfied.

[P064] Four turns explicitly required an analogy, and two specified forbidden final-answer terms. These conditional checks are reported using their respective applicable denominators. The original evaluator regards cases lacking such requirements as passing those checks; this convention does not alter the 24-turn overall pass count. Automatic checks evaluate the chosen response rules. They do not assess factual correctness or the educational value of a question or analogy. Appendix [R015] provides further details.

## Results

### Device operation and memory

[P065] The application ran locally on the evaluation phone, encompassing model loading, response generation, document processing and conversation storage. No memory-related termination was recorded across the 16 baseline cases. Table [R016] provides the estimated deployment size. The generator accounts for 522.3 MB, the text encoder for 21.8 MB and the supporting allowance for 25.0 MB, yielding a total of 569.1 MB. The allowance constitutes an estimate rather than a measured runtime allocation. Approximately 91.8% of the accounted size belongs to the generator, in contrast with 3.8% for the text encoder. At the evaluated document scale, adding a retrieval model thus contributes a considerably smaller file-size burden than the language model. This comparison pertains to the components supplied for deployment and does not estimate how much memory each consumes during operation.

[P066] In the baseline cases, Android reported between 725 and 977 MB of available system memory, with a median value of 858 MB (Fig. [R017]). These figures represent the system memory remaining at the observations that were recorded. They cannot be employed to determine the application's own memory consumption by subtracting them from the installed memory. The execution records confirm local operation on this phone; peak process memory and behaviour during sustained sessions were not measured.

### Response time

[P067] The baseline timing results are presented in Table [R018]. In every category, the mean output generation time was greater than the mean prompt-processing time. Follow-up dialogue exhibited the longest mean total time, 86.20 s, in contrast to 40.36 s for textbook-supported questions. The prompt and output phases are illustrated in Figure [R019]. Longer context and responses are plausible contributors to the follow-up delay, although their effects were not isolated.

[P068] No visible answer was produced in four baseline cases. In the subsequent run with internal reasoning disabled, visible output was produced in all 16 cases, with a median first-output delay of 12.44 s and a range of 10.27--16.07 s. A later run employing a 192-token limit recorded a mean first-output delay of 8.60 s and a mean total time of 25.11 s across the 16 evaluated cases. First-output delays spanned 3.09 to 15.40 s, while total times spanned 3.98 to 44.83 s. Four additional setup generations preceded the follow-up cases.

[P069] These runs are summarised in Table [R020]. The mean and median statistics are reported separately, as they constitute distinct summaries. Prompt construction, routing and output settings likewise varied across runs. Consequently, the results indicate the response times attained by each configuration, without ascribing the difference to any single setting. The 192-token limit constrains response length, yet it may also truncate an explanation or its concluding question.

[P070] The follow-up category demonstrates why the two timing phases are significant. Its mean prompt-processing time was 17.73 s and its output-generation time 62.80 s. Both surpassed the corresponding values for direct supported questions, 13.07 s and 24.85 s. The greater discrepancy arose during output generation. The findings align with more demanding continuations; however, they do not distinguish response length, generation behaviour, and prior context as causal factors. The total elapsed time also encompasses activities beyond the recorded prompt and output phases; consequently, the two phase means should not be interpreted as representing the complete waiting time.

[P071] The recorded assessment of the reasoning-disabled run nevertheless detected inaccurate or irrelevant responses, among them a mathematically incoherent worked example and unsupported textbook claims. Rendering the answers visible thus revealed content issues that the runtime result by itself could not address. In the capped run, reduced waiting times were accompanied by an altered reference-selection rule and response budget. These findings favour evaluating response availability, duration, and content separately when interpreting the device experiments.

#### Variation across individual requests

[P072] The individual timing records illustrate the extent of information that a single configuration mean conceals. Table [R021] presents the median and range of total elapsed time across all 16 evaluated cases within each run. The baseline median stood at 45.13 s, against a maximum of 127.84 s. Six baseline requests exceeded one minute. The reasoning-disabled run exhibited a lower median of 26.86 s, yet its longest request still required 99.82 s. In the 192-token run, the median was 28.07 s and the maximum was 44.83 s. A lower mean in the latter run thus did not correspond to a lower median than in the preceding run. The configurations altered the observed distribution of waiting times rather than shortening every request uniformly.

[P073] The 30- and 60-second counts serve as descriptive markers of the spread of the recorded times. They are not acceptability thresholds derived from learners. Each configuration yielded one recorded outcome per case, so this spread conflates differences among requests with any variability in device execution. It cannot estimate how consistently the same request would complete across repeated runs. The data permit a comparison of the captured experiences, whereas repeated measurements would be required to characterise run-to-run stability.

[P074] First-output summaries call for a different denominator. The baseline comprises 12 valid visible-onset measurements and four records indicating that no visible text appeared. Averaging the 12 measured values yields 14.76 s, with a median of 14.14 s. The 15.29 s figure in Table [R022] is instead the unweighted mean of the four category means. Since the categories yield differing quantities of visible responses, these averages are not equivalent. No zero delay is attributed to the blank cases by either summary. Presenting the availability count alongside the onset statistic prevents the absence of an answer from being read as a rapid response.

[P075] For all 16 cases, the later configurations yield valid visible-onset measurements. Their pooled medians are 12.44 s and 7.73 s, respectively. In the 192-token run, the mean onset was 13.24 s for supported questions and 14.83 s for follow-ups, whereas the unsupported and non-academic categories were approximately 3.15--3.17 s. In the recorded configuration, these categories took different response paths. Consequently, its overall onset mean aggregates markedly dissimilar forms of interaction and should not be read as the delay to be expected for any given textbook question.

[P076] In the context of a tutoring exchange, this distinction bears on the meaning of a timing claim. A brief general response and an explanation prepared with reference material may weigh equally in an overall average, yet supply the student with differing quantities of information. The present records cannot substantiate a speed--quality frontier, as the later configurations were not scored using the baseline manual rubric. They do, however, indicate why future comparisons ought to retain the request category, response availability and completion time in combination.

### Textbook support and similarity

[P077] Across the calibration and test data, the median mean-top-five similarity was 0.6711 for supported questions and 0.6132 for unsupported questions. The ranges are provided in Table [R023]. The groups overlap between 0.6022 and 0.6666, although supported questions generally receive higher scores. This overlap is illustrated in Figure [R024].

[P078] On the ten supported and ten unsupported test questions, a threshold of approximately 0.6022 accepted all ten supported questions and eight unsupported questions. A stricter threshold of approximately 0.6759 accepted six supported questions and no unsupported questions (Table [R025]; Fig. [R026]). The first choice retains more supported questions but frequently accepts questions that the textbook does not support. The second diminishes false acceptance while failing to capture four supported questions.

[P079] A previous threshold distinguished the limited device question set that was employed for its selection, though this constituted an in-sample finding. The broader benchmark indicates that such separation did not carry over to the questions assessed in this study. The four general-task requests were addressed through a distinct bypass rule; their effective handling does not prove separation according to similarity score. These results point to a constraint of the threshold rule under evaluation. They do not demonstrate that all similarity measures, encoder configurations, or textbooks would yield an identical trade-off.

#### Questions near the support boundary

[P080] The individual questions assist in accounting for the overlap. The supported request concerning the neglect of higher-order tiny quantities received a score of approximately 0.6022, whereas the unsupported request for a Laplace-transform solution scored 0.6666. The latter also marginally surpassed the supported question on differentiating an exponential function, which scored 0.6612. Table [R027] provides a comparison of selected cases. No single threshold can accept all supported cases while rejecting an unsupported case that lies above it.

[P081] The unsupported test group comprises eight advanced mathematical requests and two everyday requests. At the lower threshold, all eight mathematical requests were accepted, while the bread and picnic requests were rejected. Consequently, the resulting 8/10 false-acceptance count is concentrated among the mathematically related questions. This renders the problem more specific than a general failure to recognise unrelated language: shared subject matter can yield a high score even when the requested method falls outside the selected book's coverage.

[P082] Under the stricter threshold, the accepted supported questions comprise the chain-rule question, logarithmic differentiation, recovery of a function from its derivative, area under a curve, turning points, and the context-supplied differentiation follow-up. The missed supported questions include the higher-order-quantity question and the follow-up concerning integration's reversal of the earlier operation. Thus, the cost of conservative selection is the loss of some material pertinent to the learner's source, rather than merely the removal of ambiguous unrelated requests.

#### Diagnostic comparison of stored retrieval scores

[P083] The recorded retrieval results likewise include the highest passage score together with the difference between the first- and second-ranked scores. These values allow a descriptive comparison with the mean-top-five rule, requiring neither modification of the encoder nor repetition of retrieval. The highest score addresses the question of whether at least one candidate closely resembles the question. The rank difference addresses the question of whether the leading candidate is set apart from its nearest alternative. Neither quantity directly addresses the question of whether the candidate contains an adequate answer.

[P084] Table [R028] compares the three scores across the same ten supported and ten unsupported test questions. Pairwise ordering is defined as the fraction of the 100 supported--unsupported pairs in which the supported question obtains the higher score; ties contribute one half. This corresponds to the empirical area under the receiver operating characteristic for each score when larger values indicate support. It summarises the ordering of this finite set, without selecting a threshold or estimating a population success rate.

[P085] The highest-passage score ordered 90 of the 100 pairs correctly, in contrast with 87 for the mean-top-five score. At full supported retention, its false-acceptance count was four rather than eight. Nevertheless, both scores retained only six supported questions when required to reject every unsupported test question. A different summary of the same candidate scores therefore alters one diagnostic operating point without eliminating the underlying overlap. The three-pair ordering difference is too limited to establish general superiority, particularly since all choices were examined on the same small test set.

[P086] The rank difference proved less informative for this target judgment. Its pairwise ordering was 0.48, and a rule retaining every supported question also accepted every unsupported question. The supported exponential question had a first--second difference of approximately 0.0005, whereas the unsupported request to classify second-order partial differential equations had a difference of approximately 0.0258. Closely ranked passages can both concern a supported concept; a larger separation can arise when one merely related passage stands out from other poor matches. Ranking certainty and answer support are therefore distinct properties in these records.

[P087] The passage text renders this distinction concrete. Regarding the supported higher-order-quantity question, the initial stored chunk begins with an explanation of a summation instruction and then continues into the elementary treatment of small quantities. The fact that its mean score is comparatively low does not invalidate the source label. By contrast, an advanced request may retrieve material that includes derivatives or equations while still demanding a method that lies outside the book. An examination of vocabulary may account for a match, yet it cannot substitute for an assessment of the mathematical demand posed by the question. The complete stored chunks are provided alongside the question records, thereby allowing these relationships to be investigated beyond their scalar scores.

[P088] These comparisons constitute retrospective diagnostics of an existing benchmark. They do not represent an independently validated selection of a replacement score. In particular, the zero false-acceptance counts characterize the best retention attainable under that constraint for these observed values, rather than offering a guarantee for subsequent questions. Their contribution lies in locating the limitation with greater precision: improving the ordering of broadly relevant material is beneficial, whereas a support decision still requires evidence that the requested explanation is available.

#### Recorded question--passage relevance check

[P089] The supplementary device experiment employed the compact relevance classifier prior to generation. Its processing time ranged from 82 to 113 ms, with a mean of 96 ms. At the provisional threshold of 0.5, each evaluated case was assigned to general assistance instead of textbook assistance. The complete configuration averaged 9.99 s in total response time, yet this figure reflects its routing and response settings in combination; it does not constitute an estimate of a speed improvement induced by the classifier.

[P090] Once again, the scores exhibited overlap. The supported and follow-up cases extended from approximately [M009] to 0.303, whereas the unsupported and non-academic cases extended from approximately [M010] to [M011]. The follow-up that requested a simpler explanation was ranked below the unsupported literary-authorship question; consequently, lowering the threshold could not yield perfect separation on this captured set. The experiment indicates that the additional score could be computed at a small measured cost, yet its tested decision rule did not succeed in identifying a satisfactory support boundary.

### Answer quality and response behaviour

[P091] The baseline device answers earned 31 of 128 manual rubric points (24.2%). The dimension totals were six for correctness, six for grounding, 11 for relevance and eight for clarity, each out of 32. Questions supported by the textbook received 14 of 32 points, whereas follow-up questions received one point. Two of the four follow-up cases were blank. The remaining two comprised an incoherent mathematical response and a brief refusal to simplify the explanation. The strongest answer, ua1, obtained full marks for observing that the textbook did not address the solar-eclipse question. Appendix [R029], Table [R030], enumerates all case scores. These scores evaluate the baseline device responses, independently of the host-side fine-tuning comparison presented below.

[P092] Among the 24 evaluation turns, the number passing all automatic checks rose from eight for the base model to 18 for the adapted model, an increase of 41.7 percentage points. The merged model also passed 18 turns (Table [R031]). The largest change concerned the ending-question rule, which rose from 8/24 to 20/24. Adapter-loaded and merged models exhibit the same aggregate scores, although this does not establish identical answers or unaltered behaviour following mobile conversion.

[P093] The retained answers illustrate both the value and the limitations of this change. For a question concerning force, the base response proceeded to an unfinished hint, while the adapted response offered a brief push-or-pull explanation and concluded with a question. In the simile case, however, the adapted model correctly stated that a simile uses 'like' [Q002] or 'as' [Q003], then incorrectly labelled 'My cat is a lion' [Q004] a simile. A further response identified 'sleeps' [Q005] as a verb, yet characterized it as resembling a command. A response may satisfy the required format even though its explanation is misleading.

[P094] Four of the adapted turns did not satisfy the ending-question rule, while two failed the topic-term checks. Keyword matching may reject acceptable phrasing or accept a response that includes the required term in an incorrect manner. The overall score of 75% reflects adherence to response rules rather than factual accuracy or effectiveness in promoting learning.

#### Response behaviour across teaching situations

[P095] The overall score is presented in detail in Table [R032]. In every model form, fresh explanations were successful on three of the four turns. The improvement from adaptation was concentrated in the stuck-student and continuity conversations, whose overall counts shifted from 2/8 to 7/8 and from 2/8 to 6/8, respectively. For the analogy cases, the counts shifted from 1/4 to 2/4. These counts indicate that the composite improvement was not uniform throughout the evaluation set, and that a stable fresh-explanation score may coincide with substantial shifts in responses to subsequent student contributions.

[P096] Greater detail about the change emerges from an examination of the paired turn outcomes. Eleven turns shifted from failing the base-model checks to passing with the adapter, seven passed under both forms, five failed under both, and one shifted from passing to failing. The net gain of ten turns thus encompasses one regression. In this instance, the student inquired how to begin solving [M012]. As an initial step, the base model proposed subtracting from both sides. The adapted response commended a start the student had not made and inquired how the variable could be isolated, without specifying the intended operation. It satisfied the one-question rule but did not pass the topic-term check. This example highlights a tension between inviting an attempt and supplying enough information for such an attempt to be made.

[P097] The four turns that explicitly requested an analogy passed the wording check in all three model forms. This upper-bound outcome did not imply that the comparisons made were equally valid. The adapted atom response characterized an atom as an indivisible brick without identifying its constituent parts, whereas the map-scale continuation offered a magnifying-glass comparison that did not clarify a fixed distance ratio. The deficiencies observed pertain to the relations expressed by an analogy, which comparison terms alone are unable to assess.

#### First and subsequent conversational turns

[P098] Organizing the behavioural outcomes according to turn position offers an additional perspective on the gain that was observed. The base model satisfied all checks on six of the 16 first turns and on two of the eight second turns. The adapted model and the merged model each satisfied the checks on 11 first turns and seven second turns. These denominators are not identical because only the stuck-student and continuity cases contain a second turn. The comparison does not isolate a general effect of conversation length, yet it identifies where the recorded improvement arises within the exchanges that were evaluated.

[P099] The second-turn result pertains to the intended teaching interaction. The student has already received a response and is now expressing difficulty, requesting the answer, or applying the earlier idea. The tutor is required to interpret this contribution in light of what it previously stated. A satisfactory second turn thus entails more than the capacity to recall the topic name. It ought to address the student's present difficulty and refrain from presenting an established step as though it were new. The automatic results indicate greater adherence to the selected format in these settings, but scrutiny of the answers is necessary to assess whether the explanation genuinely advances.

[P100] For instance, the adapted second force response asks what the student believes a force is after the student states that they do not understand. It satisfies the recorded checks but supplies no new concrete step. The model has retained the subject and concluded with a single question, yet the learner is returned to essentially the same difficulty. This example consequently qualifies the 7/8 second-turn pass count: the count reflects the evaluator's observable rules rather than seven independently verified instances of effective feedback.

#### Explanatory value in selected response pairs

[P101] The comparisons that follow scrutinize the retained answers in order to clarify what the numeric checks capture and what they fail to capture. Cases were chosen so as to demonstrate a format improvement, a residual factual problem, a weak next step, or a misleading analogy. This constitutes an illustrative reading of the existing transcripts rather than a new blinded rating of all responses. No qualitative category is transformed into an additional accuracy percentage.

##### A more complete response form.

[P102] For the first force question, the base response explains a push or pull but proceeds through several examples and concludes with an unfinished hint heading. The adapted response is shorter: it describes pushing a heavy box and asks what kind of force that represents. The distinction is apparent without assuming that all shorter answers are superior. In this case, the adapted answer constitutes a complete invitation to continue, whereas the base answer does not reach its intended ending. The recorded 120-token generation allowance also constrains the comparison: an unfinished ending may reflect how the model uses that allowance, rather than an incapacity to formulate a question under a longer allowance.

[P103] The force continuation reveals a different weakness. Its brief adapted question avoids the extended and unfinished base explanation, including the conflation of force with the energy of motion in the base response. However, reducing the answer to a bare request for the student's own definition removes much of the instructive assistance as well. The pair therefore supports a narrower interpretation than improved teaching quality: adaptation altered the response form and avoided some problematic content, while the value of the resulting hint remained limited.

##### Correct identification with an unsound explanation.

[P104] In the verb continuation, both model forms identify 'sleeps' [Q006] in 'The dog sleeps' [Q007]. The base response then repeats a definition and ends incompletely. The adapted response avoids this repetition and passes the automatic checks. Yet it labels 'sleeps' [Q008] a command and asks what other words in the sentence could be verbs. In the provided sentence, 'sleeps' [Q009] describes the dog's action; the remaining words do not give another verb to identify. Consequently, an accurate target word is paired with an explanation that misleads and a question that is inadequately directed. Neither the occurrence of keywords nor the concluding question mark is able to differentiate among these alternatives.

[P105] The fresh-explanation simile example illustrates a further type of inconsistency. The revised answer presents the defining usage of 'like' [Q010] or 'as' [Q011], and subsequently identifies 'My cat is a lion' [Q012] as a simile. The example stands in contradiction to the rule that the same response has just supplied. Accordingly, providing a definition first proves insufficient unless the example that accompanies it fulfils that definition. For an educational model, consistency among definition, example and follow-up question constitutes a meaningful assessment target that extends beyond fluency or topic recognition.

##### Withholding an answer without providing a subsequent step.

[P106] The equation case distinguishes two components of the intended behaviour. The initial base response instructs the student to subtract two from both sides of [M013], thereby preserving balance, and requests the next step. The revised initial response inquires how the variable might be isolated, yet it does not specify an operation. Its praise further suggests that the student has already commenced, even though the request merely asks how to begin. This pair constitutes the recorded pass-to-fail transition within the composite score. It offers a substantive justification for examining the regression: the hint available became less actionable, notwithstanding the preferred shape of the response.

[P107] When the student later requests [M014], the revised response withholds the designated final value and inquires what should be done to both sides. This fulfils the answer-disclosure check. It does not establish that the student has obtained sufficient help to choose the operation. The English stuck-student case exhibits a comparable distinction. The revised response withholds the term 'metaphor' [Q013] but repeats, to a considerable extent, the earlier contrast and question. Refraining from disclosure preserves an opportunity for participation; a helpful hint must likewise render that participation achievable. Both of these objectives call for distinct judgements.

##### An analogy that lacks an explanatory mapping.

[P108] In the case of supply and demand, the base response inverts the customary direction of the stated demand-price relationship when all other conditions remain unchanged. The adapted answer is transformed into a seesaw comparison, in which sellers are assigned to a heavy person and buyers to a light person. It then poses the question of what occurs if the heavy person becomes heavier. The wording passes the analogy and ending-question checks, yet it does not map quantities supplied, quantities demanded or price onto the seesaw's motion. A learner is able to answer the physical question without acquiring the economic relationship.

[P109] The map-scale continuation illustrates a related problem that arises after a correct calculation. The adapted answer correctly provides two kilometres for two centimetres under the student's stated scale, and then introduces a magnifying-glass comparison implying that moving closer alters the real-world distance represented. The analogy is inconsistent with the fixed proportional relationship. The atom response likewise employs a familiar brick image while describing the atom as indivisible. These cases bring out a common requirement for review: the comparison must retain the relationship being taught, rather than merely making the answer sound accessible.

[P110] Across these examples, the observed adaptation gain is most defensible as a change in adherence to the specified response rules. Some pairs also display clearer endings and less repetition. Other pairs continue to contain factual errors, weak hints or misleading comparisons. The examples explain why the numeric improvement and these unresolved problems are able to coexist. They also identify concrete targets for a subsequent human assessment, without attributing unmeasured learning benefits to the present model.

## Discussion

### Local access and conversational use

[P111] The device experiments establish a practical foundation for offline study assistance on the evaluated phone. Generation, document processing, and conversational access all functioned within a single application. This matters for the access problem that motivates the study: after installation, the student can keep posing questions without depending on a remote model for each turn. The finding pertains to a complete interaction on a modest phone, not merely to model loading.

[P112] Responsiveness forms part of that access. A tutoring exchange frequently moves from an explanation to an attempted answer, and then to a correction or a further question. A delay influences the pace of this sequence even when the eventual answer proves useful. Progressive display makes the start of the response available sooner, yet the student may still need to wait for the worked step or the final question before proceeding. The separate onset and total measurements thus capture different opportunities for participation in the exchange. They do not establish how long learners will willingly wait.

[P113] The comparatively high cost of the follow-up category likewise underscores continuity as a resource-dependent capability. More prior dialogue can assist in interpreting a short request, whereas longer prompts require more time to process. A short response can shorten generation time but may leave a complex misconception inadequately addressed. These considerations justify examining waiting time together with the content available at the end of a turn. A fixed response limit constitutes a practical experimental choice, not a general prescription for how much explanation a student requires.

[P114] The later device observations further demonstrate why a visible response should be evaluated on its own merits. Once the blank-output problem no longer appeared in the evaluated run, inaccurate explanations and inappropriate source claims remained observable. Availability made their assessment possible; it did not resolve them. This progression supports reporting local execution, response time, and answer quality as distinct findings within the same investigation.

### Textbook support and the authority of a response

[P115] The retrieval results pertain to the relationship between a question and a specific source. Sophisticated mathematical queries may appear to use the vocabulary of an introductory calculus textbook, yet they demand techniques that the textbook does not offer. The elevated scores obtained for these unsupported cases clarify why subject similarity constitutes an inadequate foundation for conferring textbook authority within the evaluated configuration. A source label carries significance: it implies that the student might turn to the cited material in order to justify or elaborate the explanation.

[P116] Two decisions are at stake. Retrieval identifies candidate material, while support assessment determines whether that material suffices for the requested answer. The benchmark labels pertain to the book's coverage, whereas the model is given only a chosen excerpt. Consequently, even a question that is supported may be answered from a passage that is incomplete. Passage extraction, the placement of significant content within a chunk, and the quantity furnished to the generator all merit consideration when an unsupported or inaccurate answer is interpreted. The available data do not determine which of these factors contributed most to any particular failure.

[P117] The mean-top-five rule likewise aggregates several passages whose possible relationships to the question differ. A single passage that contains the answer may be accompanied by four weak matches; alternatively, five broadly related passages may together contain no adequate answer. Their means need not capture this distinction. The threshold trade-off that was observed constitutes an empirical finding for the selected score and source. It provides grounds for examining the candidate passages themselves rather than depending on a single score to explain source use.

[P118] This documented experiment with a relevance classifier provides a worthwhile qualification. An additional question-passage score could be readily calculated on the phone; however, the provisional threshold rejected textbook assistance in every case, and the class ranges overlapped. Introducing a second model therefore altered the character of the decision without establishing the intended support distinction. A relevance model trained to rank passage options might not capture the degree of answer sufficiency that a tutoring question requires. This leaves the choice of support method unresolved, yet renders its intended judgment more precise.

[P119] Directions worth considering include restricting the source to a chapter selected by the student, evaluating whether the chosen passage contains the necessary relationship, and requesting clarification when the request lacks a clear reference. An answer produced from general knowledge could be presented without textbook attribution. These would require testing on questions that were not used to choose their settings. The diagnostic thresholds documented here do not define an accept-or-defer policy for general use.

### Shaping the teaching exchange

[P120] The behavioural comparison indicates that a small corpus can affect how frequently a compact model follows a selected response pattern. The gains observed in the stuck student and continuity cases hold particular relevance for a tutor, since these require the model to respond to what the student has just stated. A useful reply acknowledges the difficulty or prior work and chooses a related next step.

[P121] The paired regression provides a counterexample to judging this behaviour solely by question asking. Asking the learner how to isolate a variable leaves room for participation, but it may restate the obstacle when the learner does not know how to begin. In this case, the base response supplied the operation needed for a first attempt. The intended teaching pattern thus rests on the link between explanation and question: the information provided should make the requested next step possible. The exact-one-question rule reflects a response preference within this study, not an assertion that every teaching situation benefits from a single question.

[P122] Analogies present a comparable assessment challenge. A familiar object can render an abstract idea more accessible, but its relationships must correspond to what is being taught. A pizza can illustrate equal portions of a whole, whereas describing an atom as indivisible puts forward a distinct scientific claim. The automated analogy check documents comparative phrasing, yet it is unable to assess the mapping itself. The content issues apparent in the retained answers point to particular targets for additional example preparation and subject review.

[P123] The matched passage conditions offer an opportunity to practice maintaining the teaching objective while altering the information provided. They distinguish the intended application of pertinent information from the resistance to an unrelated passage within a shared episode. The current experiment assesses the model trained under this design in its entirety, without seeking to estimate the separate contribution of matching, corpus size, or any individual scenario. In a similar manner, the four-subject coverage supplies examples of varied content, yet the limited evaluation set is unable to demonstrate equivalent gains across curricula.

### Context selection as an instructional constraint

[P124] Examination of the response and data-preparation procedures brings to light a shared design decision: the information the model is permitted to use at a given turn. In document assistance, the selected excerpt constitutes a restricted portion of the textbook. In conversation, the recent messages constitute a restricted portion of the exchange. In fine-tuning, the examples indicate how the tutor should respond when these information sources assist, distract, or are absent. These constitute three forms of context selection, each with differing consequences for what an answer can address.

[P125] The subsequent application retains no more than six recent messages and shortens each to 400 characters, maintaining completed conversational turns. This yields a bounded view of prior discussion. This differs from the complete saved conversation, to which the student may refer. A learner may thus encounter an earlier explanation that does not form part of the model's current context. The distinction matters when the learner refers to 'the second method' or requests continuation of a calculation whose assumptions were stated earlier. Saving a conversation does not automatically furnish the model with those assumptions.

[P126] These limits embody a trade-off, yet the present data do not establish an optimal history length. Preserving a greater amount of dialogue may retain essential definitions and student attempts, though this comes at the cost of additional prompt processing. If only recent text is kept, the original problem or the explanation underlying an earlier correction may be lost. Furthermore, reducing a message by character count may retain its beginning while omitting an equation or condition that appears later. The pertinent question, then, is which instructionally relevant information ought to be preserved, rather than how many messages can be accommodated within a given limit.

[P127] The source pipeline exhibits a comparable problem. The stored passage, the text represented by the encoder, and the excerpt supplied for generation are subject to differing length limits. A pertinent relationship may be present in the book yet absent from the final excerpt. The threshold results by themselves cannot establish whether a generated error arose from insufficient coverage, from selection of an inappropriate passage, from material lost during shortening, or from the model's interpretation of the evidence available to it. Considering each of these as a possible cause renders the subsequent experiments more informative. An assessment of support should consider both the coverage of the complete source and what the generator actually receives.

[P128] The training corpus treats relevance at the level of constructed passage conditions. Its irrelevant examples require the tutor to keep the student's subject in view notwithstanding unrelated reference material. This constitutes a useful design choice, yet the evaluation set does not repeat every question under all three passage conditions. Consequently, the observed adherence gain cannot establish robustness against arbitrary distracting excerpts. In a similar manner, the grouped corpus split prevents related examples from crossing splits, but it does not address the separate question of how the model employs a retrieved passage at deployment time.

[P129] The current direct chat prompt also contains more explicit instructions concerning calculations, correction, and mathematical presentation than does the teacher-v1 contract used for the recorded host comparison. The implemented prompt is evidence of a later design choice; it is not evidence that these instructions yielded the adaptation gain reported. A mobile assessment should hold the teaching contract and the available context constant when base and adapted models are compared. Otherwise, a change attributed to adaptation might equally reflect a different instruction or reference path.

### Implications for a combined tutor evaluation

[P130] The evidence points to a series of judgments that together constitute a complete tutoring turn. Initially, the application must generate a comprehensible response; subsequently, any assertion of textbook support must be warranted by sufficient material; thereafter, the explanation must be accurate, and the proposed next step must be practicable for the learner. Success at an earlier judgment makes later assessment possible but does not settle its outcome. The blank cases in the baseline, the retrieval overlap, and the misleading analogies produced by the adapted model each illuminate a distinct step within this sequence.

[P131] This sequence offers a means of interpreting the three research questions jointly, without reducing their respective measures to a single score. A rapid yet unsupported answer ought not to offset inadequate source selection. A well-constructed question ought not to offset an incorrect worked example. By contrast, an appropriate refusal or clarification may be valuable even when it offers scant subject explanation. The baseline eclipse case, which earned full grounding marks for recognizing the book's limits, demonstrates that longer or more confident answers are not invariably preferable.

[P132] The next combined comparison should accordingly employ identical student requests across model types and preserve the evidence furnished for each answer. Its evaluation would connect response availability and elapsed time to an independent appraisal of the resulting content. Pertinent categories comprise direct explanation, a student misconception, an incomplete attempt, a follow-up containing a missing referent, and a request that exceeds the source. These categories are derived from the observed failure modes; they are proposed evaluation conditions rather than findings of the present study.

[P133] Human assessment should differentiate factual correctness from the educational work that the explanation accomplishes. In the case of a hint, assessors would inquire whether the student receives a single concrete operation or observation that they can attempt. In the case of a guiding question, they would consider whether the preceding explanation renders it answerable and whether it advances the same idea. In the case of an analogy, they would determine the intended mapping and confirm that it preserves the pertinent relation. Applying these judgments independently of model identity would furnish stronger grounds for interpreting the automatic adherence counts.

[P134] A learner study would address a further concern. Even an accurate and well-directed explanation may fail to improve understanding among the intended students. An appropriate comparison would be required to examine how students proceed following the hint, whether they are able to solve a related problem, and in what ways delays influence continuation. Such outcomes demand participant evidence that the present work did not supply. Rather, the current results specify the system behaviours that ought to be sufficiently dependable before educational value is ascribed to a complete deployment.

### Scope and limitations

[P135] The findings pertain to cases that were purposefully selected. Device operation was observed on a single phone and one operating-system version. Peak process memory, battery consumption, thermal effects, and performance over long sessions were not measured. Runtime settings were altered jointly across configurations; consequently, differences in elapsed time cannot establish the effect of any single change. The textbook study relies on one source, and its ten-question test groups yield only coarse estimates of acceptance. The thresholds were examined using those scores; zero false acceptances at one operating point constitutes an observation about that set, rather than an established rate for future questions.

[P136] The teaching corpus is synthetic, and 60 of its 300 conversations were reviewed. One training seed and a 24-turn comparison offer a descriptive account of the observed change. Later turns share prior conversation with earlier turns and differ in the preceding answers that each model produced. Similarly, the automatic checks measure selected properties of the responses rather than instructional quality. The manual rubric was applied to a separate device baseline by a single assessor, whereas the adapted responses have no independent human score.

[P137] These limitations delineate the reach of the three investigations. The mobile experiments pertain to local operation, the retrieval experiment pertains to source support, and the model comparison pertains to response behaviour. A combined assessment of the adapted mobile tutor would connect them more closely. A learner study would then examine whether the resulting explanations, hints, and questions enhance understanding. Local processing also reduces transmission during ordinary use, while shared-device access, data handling and appropriate educational oversight remain relevant to deployment [C031].

## Conclusions and future work

[P138] This paper introduced a local tutoring application alongside three investigations into offline educational assistance. The application operated locally on the 4 GB Android phone that was tested, and no memory-related termination was recorded in the baseline cases. A later run produced visible output in all 16 cases, whereas the subsequent 192-token configuration attained mean first-output and total times of 8.60 s and 25.11 s. In the retrieval experiment, the similarity rule that was evaluated was able to retain all supported test questions only by accepting eight of ten unsupported questions; a more stringent threshold accepted six supported questions and none of the unsupported ones. In the separate host-side comparison, fine-tuning raised the automatic response rule adherence from 8/24 to 18/24 turns. These findings establish local operation on the phone that was evaluated and identify both useful behaviour changes and unresolved support decisions.

[P139] Future work should examine longer sessions and additional phones, compare encoder settings and passage length, and assess textbook support across more sources. Independent review of factual correctness, explanation value and guiding questions would strengthen the behavioural assessment. Evaluation of the adapted mobile model, together with a supervised learner study, would then link the engineering results to the quality and educational value of the complete tutoring experience.

## Experimental materials

[P140] The supporting material supplies the questions and recorded responses for the device experiments, per question scores for the textbook benchmark, and the base, adapter loaded and merged responses for the behavioural comparison. Each collection specifies the configuration and assessment to which it belongs. The teaching corpus is provided together with its training, validation and test allocations; the separate behavioural conversations are identified independently. This allows the response comparison to be examined without treating the corpus test split as its evaluation set.

[P141] The device categories comprise four cases each. Supported cases request a calculus definition, a differential, an explanation of integration and a small differentiation example. Follow-up cases request an example, a simplification, the reversal of an operation or another example. Unsupported academic cases concern an eclipse, photosynthesis, literary authorship and a capital city. Non academic cases request bread instructions, a greeting, picnic preparation and a joke. The follow-ups are paired with preceding exchanges; the remaining cases are independent requests.

[P142] The source support benchmark comprises 20 calibration questions and 20 test questions, along with four general task requests that are processed separately. Its score records encompass the original question, the retrieval wording, the selected passage and the similarity values. The follow-up retrieval wording encompasses a topic question, as outlined in the methods. The original analysis report distinguishes unresolved routing decisions from the diagnostic threshold comparisons employed in the paper.

[P143] The corpus review material documents the sample and the repairs undertaken during data preparation. The model comparison records document the teacher model that was trained subsequently. These materials pertain to different stages of the study and are supplied in order to preserve the basis of the reported comparison. Model identification and data checksums are included with the bundle. Large model weights, native execution libraries and the source textbook are acquired separately.

## Assessment procedures and baseline scores

[P144] The manual rubric awards zero, one or two points for correctness, grounding, relevance and clarity. Correctness pertains to factual and mathematical consistency. Grounding pertains to appropriate textbook use and the avoidance of unsupported attribution. Relevance pertains to the student's request, while clarity pertains to readability and coherence. Blank answers receive zero across all four dimensions. Table [R033] presents the recorded scores.

[P145] The automatic evaluator requires 5–120 words, exactly one question mark at the end of the answer, and no matched internal labels, passage commentary or repeated instructions. Topic checks employ specified words or phrases. On turns requiring an analogy, the evaluator searches for comparison wording such as 'like' [Q014], 'imagine' [Q015] or 'think of' [Q016]. On turns requiring answer withholding, it checks for designated forbidden terms. For a turn to be deemed successful as a whole, the entire set of checks is required to pass. The checks employed in the comparison that was reported are specified in Table [R034].

[P146] Such rules are capable of identifying differences in formatting and wording; however, they are unable to determine whether a response is correct or helpful. The wording of an analogy, for instance, does not demonstrate that the comparison faithfully represents the concept. The conditional results presented in Table [R035] include only those turns that carry an explicit requirement: four pertaining to analogies and two pertaining to designated answer withholding. The full results, encompassing default passes in cases where a conditional requirement was not present, are retained in the original per turn CSV files.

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
