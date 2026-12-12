---
title: "About"
permalink: /about/
layout: artifact
display_title: 'Jagesh Maharjan <span class="dp">(Jugs)</span>'
kicker: "Machine Learning Engineer · Software Engineer · Singapore"
lede: "ML engineer with 8+ years across deep learning and core ML. I take models from distributed multi-GPU training through to low-latency production serving, and I build recommendation, personalisation and multi-modal LLM systems that move business metrics."
axes:
  - {c: tp, tag: "8+", text: "years in machine learning"}
  - {c: pp, tag: "GPU", text: "low-latency, high-throughput serving"}
  - {c: dp, tag: "FSDP", text: "distributed training and fine-tuning"}
  - {c: mp, tag: "RecSys", text: "recommendation and personalisation"}
header:
  image: "/images/baidu.jpg"
---

## What I work on

I work in two main streams. The first is meeting core business metrics: modelling the data, taking the model to an A/B experiment, and evaluating it on online metrics. The second is getting the most out of the GPUs and the engineering time: profiling and removing latency bottlenecks under real traffic, choosing the right hardware and serving stack, managing memory and CPU well, and keeping offline jobs cheap.

<div class="focus">
<div class="pp">
<h3>Model serving and GPU efficiency</h3>
<p>Post-training quantisation, FP16/BF16 inference, CUDA Graphs for the decode loop, and PyTorch Profiler traces of the whole request path to remove CPU and GIL overhead.</p>
<div class="reads">Read: <a href="{% post_url 2026-11-30-Self-Hosting-Gemma3-Receipts %}">Self-hosting Gemma 3 12B</a></div>
</div>
<div class="tp">
<h3>Distributed training and fine-tuning</h3>
<p>Recommendation and embedding models trained on multi-GPU clusters with DDP and FSDP, using data and model parallelism to fit larger models and shorten training cycles.</p>
<div class="reads">Read: <a href="{% post_url 2026-10-22-Nanotron-Llama-8-GPUs %}">nanotron on 8 GPUs</a> · <a href="{% post_url 2026-11-15-Torchtitan-FSDP-HSDP-8-GPUs %}">torchtitan FSDP2 and HSDP</a></div>
</div>
<div class="dp">
<h3>Multi-modal LLM systems</h3>
<p>Retrieve-then-rerank image search with Qwen-family multi-modal embeddings and re-rankers, and LLM-driven catalogue tagging with structured output and function calling.</p>
</div>
<div class="mp">
<h3>Recommendation and personalisation</h3>
<p>A four-stage recommender with a transformer user tower, page-level personalisation with multi-armed bandits, and learning-to-rank models trained online.</p>
</div>
</div>

## Experience

<div class="roles">

<div class="role">
<div class="when"><b>Jul 2022 – now</b>Singapore</div>
<div>
<h3>Software Engineer and Machine Learning Engineer</h3>
<div class="org">ShopBack (Ecommerce Enabler Pvt. Ltd)</div>
<p class="summary">I build and run the ML systems behind recommendations, personalisation, image search and catalogue enrichment, end to end: data modelling and A/B experiments, distributed training on multi-GPU clusters, and low-latency, high-throughput serving in production.</p>
<div class="stack"><span>PyTorch</span><span>TensorFlow</span><span>DDP · FSDP</span><span>Qwen multi-modal</span><span>vLLM</span><span>FastAPI</span><span>Airflow</span><span>BentoML</span><span>MLflow</span><span>PySpark</span><span>PyFlink</span><span>Kafka</span></div>
<ul>
<li><b>Model optimisation (quantisation).</b> Post-training quantisation to shrink models before serving: INT8 W8A8 with llm-compressor (per-channel static weights, per-token dynamic activations, LM head kept in full precision), FP16/BF16 mixed precision, and dropping components a workload doesn't use, such as the vision tower for text-only extraction. The result is a smaller GPU memory footprint and more room for KV cache.</li>
<li><b>Inference optimisation (vLLM).</b> Serving LLMs with vLLM: continuous batching sized to the GPU (rolling batch 8 → 32), prefix caching so about 75% of prompt tokens are never recomputed, and n-gram speculative decoding for about 1.9× requests per second with p99 latency roughly halved and no accuracy loss. Structured JSON output with xgrammar, CUDA Graphs to remove per-step kernel-launch overhead in the decode loop, PyTorch Profiler traces of the whole request path to remove GIL-bound CPU overhead, and batched multi-modal preprocessing to keep GPUs saturated. <a href="{% post_url 2026-11-30-Self-Hosting-Gemma3-Receipts %}">Read the write-up</a>.</li>
<li><b>Distributed training and fine-tuning.</b> Trained recommendation and embedding models on multi-GPU clusters with DDP and FSDP, using data and model parallelism to fit larger models and shorten training cycles. Adapted and served Qwen-family multi-modal models for catalogue tagging and retrieval. Built automated train → evaluate → deploy pipelines with Airflow, MLflow and BentoML, covering training, testing and CI/CD.</li>
<li><b>Multi-modal LLM image search.</b> A multi-stage image search: Qwen multi-modal embeddings for first-stage retrieval and Qwen multi-modal re-rankers for second-stage relevance, in a retrieve-then-rerank architecture serving current-generation models at scale. Qwen LLMs also enrich catalogue items with tags, through prompt engineering and structured-output and function-calling patterns.</li>
<li><b>Four-stage recommendation system.</b> Large-scale data exploration and distribution analysis; a sequential SKU embedding model; a Flink pipeline that aggregates temporal features; a retrieval stage on a vector database; and a ranking model with a transformer user tower and a sequential item tower. Trained with distributed data parallelism and served through an asynchronous online prediction pipeline.</li>
<li><b>Page-level personalisation.</b> Thompson-sampling multi-armed bandits to balance exploration and exploitation, data sampling from Gaussian, binomial and Bernoulli distributions, and learning-to-rank, GRU4Rec and Attention4Rec models with online training pipelines.</li>
<li><b>Multi-tenancy migration.</b> Re-architected the platform to cut resource cost and deployment time per country. With SRE and DevOps on AWS (Terraform, Kubernetes): moved standalone Redis to Redis Cluster, ran real-time schema migrations with Flyway, and migrated RDS Postgres to Aurora Postgres with horizontal partitioning.</li>
<li><b>Pricing elasticity.</b> Segmented shoppers by shopping behaviour and simulated pricing models to estimate how demand responds to price.</li>
</ul>
</div>
</div>

<div class="role">
<div class="when"><b>Jun 2019 – May 2022</b>Singapore</div>
<div>
<h3>Co-founder, Software Engineer and Machine Learning Engineer</h3>
<div class="org">Delvify Singapore</div>
<p class="summary">As a co-founder, I built the backend services and the NLP and vision models behind an e-commerce AI product, and the backend, speech recognition and NLP stack for the Dobby project, from model fine-tuning to optimised serving on Kubernetes.</p>
<div class="stack"><span>Kubeflow</span><span>Kubernetes</span><span>Docker</span><span>Horovod</span><span>TensorFlow</span><span>Keras</span><span>transformers</span><span>TensorRT</span><span>OpenCV</span><span>FastAPI</span><span>Celery · RabbitMQ</span><span>Postgres</span><span>Airflow</span></div>
<ul>
<li><b>NLP for e-commerce search.</b> Fine-tuned BERT for named-entity recognition, semantic text search and sentence embeddings, deployed through TF-Serving with similarity-search indexing.</li>
<li><b>Image-to-image search.</b> Fine-tuned Inception on a custom vision dataset and served it through TF-Serving.</li>
<li><b>Inference optimisation.</b> Optimised models with TensorRT before deployment: FP16/INT8 precision calibration, kernel auto-tuning and engine benchmarking.</li>
<li><b>Backend services.</b> FastAPI microservices with Postgres as the structured store and Celery with RabbitMQ for message queuing; a tag-container feature that streams user events through Kafka; CI/CD on GitHub Actions.</li>
<li><b>Dobby project.</b> FastAPI microservices, a master–slave MySQL setup for scaling, Celery and RabbitMQ background tasks, text search on BERT sentence embeddings, and automatic speech recognition with DeepSpeech, each served as a model endpoint.</li>
</ul>
</div>
</div>

<div class="role">
<div class="when"><b>Aug 2017 – Jun 2019</b>Shenzhen</div>
<div>
<h3>Machine Learning / Deep Learning Engineer</h3>
<div class="org">Shenzhen WaiDao (whyd.com · maybe.io)</div>
<p class="summary">I built the NLP, speech and voice-biometrics models for a language-teaching system, from language understanding and question answering to speech recognition and speaker verification.</p>
<div class="stack"><span>TensorFlow</span><span>Keras</span><span>Deeplearning4j</span><span>OpenCV</span><span>Stanford CoreNLP</span><span>AllenNLP</span><span>gRPC</span><span>MPI · OpenMP</span><span>Hadoop · Spark</span></div>
<ul>
<li><b>Language teaching system.</b> BERT for language representation on GLUE and on company data (domain, intent and entity), ensembled with a CRF; a bidirectional LSTM attention network for question answering with AllenNLP; a production language model with beam search, and gRPC for streaming audio signals.</li>
<li><b>Speech to text.</b> An attention-based LSTM model with word2vec embeddings as input features.</li>
<li><b>Language understanding.</b> Slot filling, intent detection and domain classification with attention-based LSTM models on word2vec features.</li>
<li><b>Speaker recognition.</b> MFCC feature extraction, pre-processing and transformation of audio signals; a Gaussian mixture model with a universal background model for classification; and a multi-layer CNN on audio features.</li>
</ul>
</div>
</div>

<div class="role">
<div class="when"><b>2015 – 2017</b>Beijing</div>
<div>
<h3>Research Assistant and Teaching Assistant</h3>
<div class="org">Tsinghua University · Database and Knowledge Engineering Laboratory</div>
<p class="summary">During my master's at Tsinghua, I was a research assistant in the Database and Knowledge Engineering Laboratory, and a teaching assistant for Prof. Ling Feng's course on Distributed Database Management Systems.</p>
<ul>
<li><b>Research assistant.</b> Worked in the Database and Knowledge Engineering Laboratory throughout my master's.</li>
<li><b>Teaching assistant (Sep 2016 – Jan 2017).</b> Guided students through course projects, presentations and demos, and graded assignments for Distributed Database Management Systems.</li>
</ul>
</div>
</div>

<div class="role">
<div class="when"><b>Apr 2012 – Jan 2015</b>Kathmandu</div>
<div>
<h3>ERP and Business Intelligence Consultant</h3>
<div class="org">Agile Solution Pvt. Ltd · Microsoft partner</div>
<p class="summary">As a software developer at a Microsoft partner, I built ERP and business-intelligence applications on Microsoft Dynamics NAV and SQL Server, including a system for the Government of Nepal.</p>
<div class="stack"><span>SQL Server 2008/2012</span><span>SSIS · SSAS</span><span>Dynamics NAV 2008/2012/2015</span><span>Jet Reports</span></div>
<ul>
<li><b>Subsidy management system.</b> An information management system for the Government of Nepal that manages financial data and disburses subsidies to vendors, built on Microsoft Dynamics NAV and SQL Server 2008.</li>
<li><b>HR and payroll system.</b> HR management, payroll and financial management, including the taxation system, built on Microsoft Dynamics NAV and SQL Server 2008.</li>
<li><b>Business intelligence.</b> Data integration and analysis with SQL Server Integration Services and Analysis Services, and reporting with Jet Reports.</li>
</ul>
</div>
</div>

</div>

## Writing

<div class="writing">
<a href="{% post_url 2026-11-30-Self-Hosting-Gemma3-Receipts %}"><span>Nov 2026 · LLM serving</span><b>Self-hosting Gemma 3 12B for receipt extraction</b><small>Structured-output traps, routing, autoscaling, a second region, and n-gram speculative decoding.</small></a>
<a href="{% post_url 2026-11-15-Torchtitan-FSDP-HSDP-8-GPUs %}"><span>Nov 2026 · Distributed training</span><b>torchtitan: a Llama over 8 GPUs with FSDP2 and HSDP</b><small>Where every shard lives, what each step communicates, and how DCP reshards checkpoints.</small></a>
<a href="{% post_url 2026-10-22-Nanotron-Llama-8-GPUs %}"><span>Oct 2026 · Distributed training</span><b>nanotron: a Llama over 8 GPUs, one step at a time</b><small>Tensor, pipeline and data parallelism, the 1F1B schedule, and checkpoint resume.</small></a>
<a href="{% post_url 2019-02-14-BERT %}"><span>Feb 2019 · NLP</span><b>BERT: Bidirectional Encoder Representations from Transformers</b><small>Sentence embeddings with BERT.</small></a>
<a href="{% post_url 2018-08-19-DeepSpeech %}"><span>Aug 2018 · Speech</span><b>DeepSpeech by Baidu</b><small>Speech recognition with DeepSpeech.</small></a>
<a href="{% post_url 2018-06-06-Creating-MPI-Cluster %}"><span>Jun 2018 · HPC</span><b>Creating an MPI cluster on Microsoft Azure</b><small>Setting up a multi-node MPI cluster in the cloud.</small></a>
<a href="{% post_url 2018-08-10-DP_KnapsackProblem %}"><span>2017 – 2018 · Algorithms</span><b>Dynamic programming series</b><small>Knapsack, rod cutting and change making, implemented in Java.</small></a>
<div><span>Publication</span><b>Multinomial Classification and Sentiment Analysis: Kernelling-based Strategies</b></div>
</div>

## Education

<div class="facts">
<div class="fact"><div class="when">2015 – 2017</div><div><b>MS, Computer Science and Information</b><span>Tsinghua University, Beijing · Chinese Government Scholarship (CSC)</span></div></div>
<div class="fact"><div class="when">2008 – 2012</div><div><b>BS, General Engineering (Computing)</b><span>Kathmandu, Nepal</span></div></div>
</div>

## Awards

<div class="facts">
<div class="fact"><div class="when">Nov 2019</div><div><b>Top 10 finalist, Pier71 Innovation Challenge</b><span>MPA, Singapore</span></div></div>
<div class="fact"><div class="when">Jul 2019</div><div><b>Top 10 finalist, Singapore Airlines App Challenge</b><span>SIA, Singapore</span></div></div>
<div class="fact"><div class="when">Nov 2016</div><div><b>Winner, TechCrunch TechNode Hackathon</b><span>Beijing</span></div></div>
<div class="fact"><div class="when">Jun 2016</div><div><b>Novel Project, "Web Information Retrieval"</b><span>Tsinghua University</span></div></div>
<div class="fact"><div class="when">Jan 2016</div><div><b>Best Project, "Distributed Database System"</b><span>Tsinghua University</span></div></div>
<div class="fact"><div class="when">2015 – 2017</div><div><b>Chinese Government Scholarship (CSC)</b><span>Tsinghua University</span></div></div>
</div>

## Conferences and programs

<div class="facts">
<div class="fact"><div class="when">2023</div><div><b>ACM RecSys Conference</b><span>Singapore</span></div></div>
<div class="fact"><div class="when">Dec 2019</div><div><b>Neural Information Processing Systems (NeurIPS)</b><span>Vancouver</span></div></div>
<div class="fact"><div class="when">Nov 2018</div><div><b>NVIDIA AI Conference</b><span>Sydney</span></div></div>
<div class="fact"><div class="when">Jun 2017</div><div><b>Deep Learning Summer School</b><span>Tsinghua University, Beijing</span></div></div>
<div class="fact"><div class="when">Jul 2016</div><div><b>Big Data Summer School</b><span>Tsinghua University, Beijing</span></div></div>
<div class="fact"><div class="when">Jun 2016</div><div><b>Experiencing China Summer School</b><span>Tsinghua University, Beijing</span></div></div>
</div>

Certifications: Recommendation Systems with TensorFlow on GCP · Introduction to TensorFlow for AI, Machine Learning and Deep Learning.

## Skills and languages

<div class="facts">
<div class="fact"><div class="when">Focus</div><div><span>Distributed training (DDP, FSDP) · LLM fine-tuning and serving optimisation · machine learning · deep learning · NLP / NLU · recommendation systems · full-stack development · RDBMS</span></div></div>
<div class="fact"><div class="when">Code</div><div><span>Python · Java · C# · C++ · SQL / NoSQL · Shell</span></div></div>
<div class="fact"><div class="when">Speak</div><div><span>English · Newari · Nepali · Mandarin · Hindi</span></div></div>
</div>

## Find me

<div class="links">
<a href="https://www.linkedin.com/in/jagesh-jugs-maharjan-4237b81b/">LinkedIn <small>jagesh-jugs-maharjan</small></a>
<a href="https://github.com/jageshmaharjan">GitHub <small>jageshmaharjan</small></a>
<a href="https://medium.com/@JugsMa">Medium <small>@JugsMa</small></a>
<a href="https://youtube.com/jugsMa">YouTube <small>jugsMa</small></a>
<a href="mailto:jageshmaharjan@hotmail.com">Email <small>jageshmaharjan@hotmail.com</small></a>
</div>
