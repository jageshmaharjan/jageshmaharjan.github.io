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
<div class="stack"><span>PyTorch</span><span>TensorFlow</span><span>DDP · FSDP</span><span>Qwen multi-modal</span><span>FastAPI</span><span>Airflow</span><span>BentoML</span><span>MLflow</span><span>PySpark</span><span>PyFlink</span><span>Kafka</span></div>
<ul>
<li><b>Model optimisation.</b> Quantisation and mixed-precision inference to cut GPU memory and raise throughput; CUDA Graphs to remove kernel-launch overhead in autoregressive decoding; batched multi-modal preprocessing to keep GPUs saturated under load.</li>
<li><b>Distributed training and fine-tuning.</b> Multi-GPU training with DDP and FSDP; adapted and served Qwen-family multi-modal models in production; automated train → evaluate → deploy pipelines with Airflow, MLflow and BentoML.</li>
<li><b>Multi-modal LLM image search.</b> Qwen multi-modal embeddings for first-stage retrieval and Qwen multi-modal re-rankers for second-stage relevance, serving current-generation models at scale.</li>
<li><b>Four-stage recommendation system.</b> Sequential SKU embeddings, Flink feature aggregation for temporal features, a vector-DB retrieval stage, and a ranking model with a transformer user tower and a sequential item tower.</li>
<li><b>Page-level personalisation.</b> Thompson-sampling multi-armed bandits, learning to rank, GRU4Rec and Attention4Rec, with online training pipelines.</li>
<li><b>Multi-tenancy migration.</b> Re-architected the system to cut resource cost and deployment time per country; Redis to Redis Cluster; RDS Postgres to Aurora Postgres with horizontal partitioning; Terraform and Kubernetes with SRE.</li>
<li><b>Pricing elasticity.</b> Shopper segmentation by shopping behaviour and pricing-model simulation.</li>
</ul>
</div>
</div>

<div class="role">
<div class="when"><b>Jun 2019 – May 2022</b>Singapore</div>
<div>
<h3>Software Engineer and Machine Learning Engineer</h3>
<div class="org">Delvify Singapore</div>
<div class="stack"><span>Kubeflow</span><span>Kubernetes</span><span>Horovod</span><span>TensorFlow</span><span>transformers</span><span>TensorRT</span><span>FastAPI</span><span>Celery · RabbitMQ</span><span>Postgres</span><span>Airflow</span></div>
<ul>
<li><b>E-commerce backend and NLP.</b> Fine-tuned BERT for NER, semantic search and sentence embeddings, and Inception for image-to-image search, served through TF-Serving with similarity-search indexing.</li>
<li><b>Inference optimisation.</b> TensorRT precision calibration (FP16/INT8), kernel auto-tuning and engine benchmarking before deployment.</li>
<li><b>Dobby backend, ASR and NLP.</b> FastAPI microservices, MySQL scaling, Celery and RabbitMQ background tasks, BERT-based text search, and speech recognition with DeepSpeech.</li>
<li><b>Event streaming.</b> A tag-container feature that streams user events through Kafka, with CI/CD on GitHub Actions.</li>
</ul>
</div>
</div>

<div class="role">
<div class="when"><b>Aug 2017 – Jun 2019</b>Shenzhen</div>
<div>
<h3>Machine Learning / Deep Learning Engineer</h3>
<div class="org">Shenzhen WaiDao (whyd.com · maybe.io)</div>
<div class="stack"><span>TensorFlow</span><span>Keras</span><span>Deeplearning4j</span><span>OpenCV</span><span>Stanford CoreNLP</span><span>MPI · OpenMP</span><span>Hadoop · Spark</span></div>
<ul>
<li><b>Language teaching system.</b> BERT ensembled with a CRF for domain, intent and entity; a bidirectional LSTM attention network for question answering with AllenNLP; a language model with beam search, and gRPC for streaming audio.</li>
<li><b>Speech to text and NLU.</b> Attention-based LSTM models on word2vec features for speech recognition, slot filling, intent detection and domain classification.</li>
<li><b>Speaker recognition.</b> MFCC feature extraction, GMM with a universal background model, and a multi-layer CNN on audio features.</li>
</ul>
</div>
</div>

<div class="role">
<div class="when"><b>Sep 2016 – Jan 2017</b>Beijing</div>
<div>
<h3>Teaching Assistant</h3>
<div class="org">Tsinghua University · Prof. Ling Feng</div>
<ul>
<li>Supported course projects and demos, and graded assignments for Distributed Database Management Systems.</li>
</ul>
</div>
</div>

<div class="role">
<div class="when"><b>Apr 2012 – Jan 2015</b>Kathmandu</div>
<div>
<h3>ERP and Business Intelligence Consultant</h3>
<div class="org">Agile Solution Pvt. Ltd · Microsoft partner</div>
<div class="stack"><span>SQL Server 2008/2012</span><span>SSIS · SSAS</span><span>Dynamics NAV</span><span>Jet Reports</span></div>
<ul>
<li><b>Subsidy management system</b> for the Government of Nepal, managing financial data and disbursing subsidies to vendors.</li>
<li><b>HR and payroll system</b> covering HR, payroll and financial management, including taxation.</li>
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
