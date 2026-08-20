# Set-cover clusters → synthesis: two worked examples (SCM corpus)

*Reconstructed from the stored set-cover index (`Benchmark/scm_setcover_index.json`) and the
merged KB (`KnowledgeBase/scm_merged/`). The synthesis texts are read verbatim from the index —
**no generator calls were made** to produce this file. KU membership and ordering are rebuilt with
the exact selection logic of `build_setcover_reports.generate_synthesis`.*

**What a "cluster" is here.** Unlike Leiden/GraphRAG community detection (which partitions the graph
by modularity), our units are **set-cover sets**: a greedy max-coverage pass picks seed concepts by
PageRank centrality and grows each into a set = seed + its ≤3-hop causal neighbourhood
(node-embedding cosine ≥ 0.45), capped at 15 concepts, until 95%
of OKU concepts are covered. Each set becomes one synthesis. Corpus: `scm`.

Each example below lists the **complete records** for every KU that fed the synthesis prompt — full
OKU definitions/hierarchy, full CKU mechanisms + conditions, full ECKU records — followed by the
generated synthesis. A `[!NOTE]` box in each example marks exactly which parts the synthesizer
actually received (the prompt truncates definitions to 200 chars, mechanisms to 140 chars, and
sends ECKUs without their basis/mechanism).

---

## Example 1 · Order management & the bullwhip effect — cluster `SET-16`

**Set-cover chose these 15 concepts as one covering set** (greedy max-coverage over the causal graph; a set is a seed concept plus its ≤3-hop, node-embedding cosine ≥ 0.45 causal neighbourhood, capped at 15 members):

> Order Batching  ·  Order Surges  ·  Order Cycles  ·  Batched Policies  ·  Order variability  ·  Order promising  ·  Customer Order Path  ·  On-Order Inventory  ·  Push Ordering  ·  Build-to-order process  ·  Periodic Ordering  ·  Order lateness  ·  Order Processing Cost  ·  Order Exaggeration During Shortages  ·  Inventory Overordering

> [!NOTE]
> **What the synthesizer actually received.** The prompt contained the concept list, each OKU **definition truncated to 200 chars**, up to 15 CKU lines as `cause →[relation]→ effect (mechanism: first 140 chars)`, and up to 15 ECKU lines as `cause →[relation]→ effect (confidence: X)` **with no mechanism/basis**. The records below give the *complete* KU content — everything the synthesizer saw, un-truncated, plus the fields it never saw (full mechanisms, conditions, hierarchy, provenance).

### Concept members — full OKU records (15)

1. **Order Batching**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/OKU-0001`
   - **definition:** Order batching is the practice of consolidating multiple orders into a single batch before placing them with a supplier. This is often done to reduce the frequency of orders and the associated costs, such as transaction and transportation expenses. However, it can amplify demand variability and contribute to the bullwhip effect in supply chains.
   - **IS-A (parent):** Supply Chain Management Practice
   - **children:** Periodic Ordering, Push Ordering, (S, s) Policies
   - **parts:** Order Consolidation, Transportation Planning, Inventory Replenishment
   - **properties:** cost_impact: high; frequency_impact: low; bullwhip_contribution: high
   - **aliases:** Order Consolidation, Batched Ordering
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

2. **Order Surges**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/OKU-0002`
   - **definition:** Order surges refer to sudden, large increases in the volume of orders placed by customers or downstream entities in a supply chain, often occurring periodically and leading to amplified variability in demand as orders move upstream. These surges are typically driven by factors such as order batching, demand forecast updating, price fluctuations, and shortage gaming, and they contribute to the bullwhip effect, which distorts demand information and leads to inefficiencies such as excessive inventory, poor customer service, and increased costs.
   - **IS-A (parent):** Bullwhip Effect
   - **children:** Periodic Order Surges, End-of-Quarter Order Surges, End-of-Year Order Surges
   - **parts:** Order Batching, Demand Forecast Updating, Price Fluctuations, Rationing and Shortage Gaming
   - **properties:** causes_bullwhip: True; contributes_to_inventory_inflation: True; linked_to_sales_quotas: True
   - **aliases:** Order Spikes, Demand Surges, Order Peaks
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

3. **Order Cycles**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/OKU-0008`
   - **definition:** Order cycles refer to the periodic intervals at which companies place orders with their suppliers in a supply chain. These cycles can be weekly, biweekly, monthly, or based on other schedules, and they often involve batching demands before issuing an order. Order cycles are influenced by factors such as the cost of processing orders, transportation economics, and the need for inventory management. They can contribute to the bullwhip effect by amplifying variability in demand as orders are aggregated and placed infrequently.
   - **IS-A (parent):** Inventory Management
   - **children:** Periodic Ordering, Push Ordering
   - **parts:** Order Batching, Order Frequency, Order Timing
   - **properties:** cost_impact: high; variability_impact: high; transportation_impact: high
   - **aliases:** Order Scheduling, Order Intervals, Order Frequency Cycles
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

4. **Batched Policies**  ·  `Wang,_X,_Disney,_SM/OKU-0010`
   - **definition:** Batched policies are ordering strategies that require orders to be placed in fixed minimum quantities, typically leading to impulsive order processes. These policies are designed to achieve economies of scale in ordering, setup, or transportation. However, they can introduce variability in orders and may not always lead to cost reductions, depending on the batch size relative to average demand.
   - **IS-A (parent):** Ordering Policies
   - **children:** Linear Policies
   - **parts:** Minimum Order Quantity, Impulsive Order Process
   - **properties:** economies_of_scale: True; order_variability: high
   - **aliases:** Batch Ordering
   - **source:** Wang, X, Disney, SM.pdf

5. **Order variability**  ·  `Wang,_X,_Disney,_SM/OKU-0003`
   - **definition:** Order variability refers to the fluctuation in the quantity of orders placed along the supply chain, often increasing as orders move upstream. This phenomenon, also known as the bullwhip effect, is influenced by factors such as limited supply, price variability, forecasting errors, lead time delays, and the structure of ordering policies. It can be measured using statistical metrics like the coefficient of variation, variance, or standard deviation.
   - **IS-A (parent):** Supply chain dynamics
   - **children:** Bullwhip effect, Order inflation, Rationing and gaming
   - **parts:** Forecasting policy, Ordering policy, Lead time, Price variability, Inventory management
   - **properties:** measurement: coefficient of variation, variance, standard deviation; causes: limited supply, price variability, forecasting errors, lead time delays; mitigation_strategies: price stabilization, everyday low price (EDLP), production smoothing
   - **aliases:** Bullwhip effect, Order inflation, Rationing and gaming
   - **source:** Wang, X, Disney, SM.pdf

6. **Order promising**  ·  `Fleischmann,_B,_Meyr/OKU-0028`
   - **definition:** Order promising is the process of determining whether customer orders can be confirmed for a requested delivery date, and if not, identifying alternatives such as delaying the order, refusing it, or offering substitute products. It involves checking the availability of materials, finished products, and capacity, and making decisions based on ATP (Available to Promise) and CTP (Capable to Promise) quantities. The process is critical for customer service, as it directly impacts order lead times and delivery reliability.
   - **IS-A (parent):** Demand fulfillment
   - **children:** Make-to-order order promising, Assemble-to-order order promising, Deliver-to-order order promising
   - **parts:** ATP (Available to Promise) calculation, CTP (Capable to Promise) calculation, Shortage planning, Repromising, Allocation of ATP quantities
   - **properties:** critical_for_customer_service: True; integrates_with: PP&S (Planning, Programming, and Scheduling) function; considers: capacity, materials, and master plan
   - **aliases:** Order confirmation, Order commitment
   - **source:** Fleischmann, B, Meyr.pdf

7. **Customer Order Path**  ·  `Gunasekaran,_A,_Patel,_C,_McGaughey,_RE/OKU-0006`
   - **definition:** The customer order path refers to the sequence of steps and channels an order traverses from the moment it is placed by a customer until it is delivered. It is a critical measure for identifying inefficiencies and non-value-adding activities within the supply chain, enabling organizations to optimize processes and improve customer satisfaction.
   - **IS-A (parent):** Supply Chain Process
   - **children:** Order Entry Method, Order Lead-Time, Delivery Performance
   - **parts:** Order Placement, Order Processing, Order Fulfillment, Delivery
   - **properties:** importance: High; purpose: Identify inefficiencies and improve customer satisfaction
   - **aliases:** Order Journey, Customer Order Flow
   - **source:** Gunasekaran, A, Patel, C, McGaughey, RE.pdf

8. **On-Order Inventory**  ·  `Wang,_X,_Disney,_SM/OKU-0001`
   - **definition:** On-order inventory refers to the inventory that has been ordered by a firm but has not yet been received. It represents the supply-line or work-in-process that is in transit or awaiting delivery. This concept is critical in supply chain management, as it influences replenishment decisions and contributes to the bullwhip effect when not properly accounted for.
   - **IS-A (parent):** Inventory
   - **children:** Work-in-Process Inventory, In-Transit Inventory
   - **parts:** Order Quantity, Lead Time, Supplier
   - **properties:** visibility: often overlooked in decision-making; impact_on_bullwhip: significant
   - **aliases:** Supply-line Inventory, Order-in-Process Inventory
   - **source:** Wang, X, Disney, SM.pdf

9. **Push Ordering**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/OKU-0009`
   - **definition:** Push ordering is a type of order batching where companies experience regular surges in demand due to periodic customer order cycles, often driven by sales incentives or evaluation periods. This results in irregular and amplified order patterns, contributing to the bullwhip effect in supply chains.
   - **IS-A (parent):** Order Batching
   - **children:** Periodic Ordering
   - **parts:** Customer Order Cycles, Sales Incentives, Evaluation Periods
   - **properties:** order_frequency: periodic; demand_pattern: surges; bullwhip_contribution: high
   - **aliases:** Periodic Order Surges, Sales-Driven Order Batching
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

10. **Build-to-order process**  ·  `Swaminathan,_JM,_Lee,_HL/OKU-0040`
   - **definition:** A build-to-order process is a manufacturing approach where products are assembled or customized only after a customer order is received. This strategy minimizes inventory costs by delaying differentiation until the latest possible stage in the production process, allowing firms to produce a wide variety of products with limited intermediate inventory. It relies on process standardization, process resequencing, and component standardization to enable flexibility and reduce lead times.
   - **IS-A (parent):** Production process
   - **children:** Make-to-order process, Assemble-to-order process
   - **parts:** Process standardization, Process resequencing, Component standardization, Vanilla boxes (semi-finished inventory), Assembly sequence design
   - **properties:** inventory_strategy: delayed differentiation; customization_point: post-order receipt; lead_time: reduced compared to traditional build-to-order
   - **aliases:** Postponement process, Delayed differentiation process
   - **source:** Swaminathan, JM, Lee, HL.pdf

11. **Periodic Ordering**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/OKU-0017`
   - **definition:** Periodic ordering is a supply chain practice where companies place orders with suppliers at fixed intervals, such as weekly, biweekly, or monthly, rather than continuously. This approach often results in larger order batches and can amplify demand variability, contributing to the bullwhip effect. It is commonly used due to factors like the high cost of order processing, the economics of full truckload shipping, and the scheduling of systems like Material Requirements Planning (MRP).
   - **IS-A (parent):** Order Batching
   - **children:** Push Ordering
   - **parts:** Order Cycle, Inventory Monitoring System, Material Requirements Planning (MRP)
   - **properties:** order_frequency: periodic (weekly, biweekly, monthly); impact_on_demand: amplifies variability; cost_factor: high order processing costs; transportation_economics: incentivizes full truckload orders
   - **aliases:** Cyclical Ordering, Fixed-Interval Ordering
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

12. **Order lateness**  ·  `Lee,_HL,_Billington,_C/OKU-0034`
   - **definition:** Order lateness refers to the delay in the delivery of a customer's order relative to the promised or expected delivery date. It occurs when products are not delivered on time, leading to customer dissatisfaction, confusion, and potential loss of goodwill. It is often influenced by inaccurate delivery status data, inefficient information systems, and poor coordination among supply chain divisions.
   - **IS-A (parent):** Supply chain performance issue
   - **children:** Late shipment, Delayed order fulfillment
   - **parts:** Delivery date, Promised delivery date, Actual delivery date
   - **properties:** impact: negative customer experience; measurement: relative to customer due dates; causes: inaccurate data, poor coordination, inefficient systems
   - **aliases:** Order delay, Late delivery, Delayed shipment
   - **source:** Lee, HL, Billington, C.pdf

13. **Order Processing Cost**  ·  `Gunasekaran,_A,_Patel,_C,_McGaughey,_RE/OKU-0014`
   - **definition:** Order processing cost refers to the financial expenses incurred during the handling of customer orders, including activities such as order entry, order follow-up, updating, discounts, and invoicing. It is a significant component of total logistics cost and plays a crucial role in determining the efficiency and effectiveness of supply chain operations.
   - **IS-A (parent):** Logistics Cost
   - **children:** Information Processing Cost, Order Entry Cost, Order Follow-Up Cost
   - **parts:** Order Entry, Order Follow-Up, Discount Management, Invoicing
   - **properties:** significance: high; impact_on_logistics: major
   - **aliases:** Information Processing Cost, Order Handling Cost
   - **source:** Gunasekaran, A, Patel, C, McGaughey, RE.pdf

14. **Order Exaggeration During Shortages**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/OKU-0005`
   - **definition:** Order exaggeration during shortages occurs when customers intentionally overstate their demand for a product in anticipation of supply constraints, leading to inflated orders that do not reflect actual needs. This behavior is a rational response to rationing mechanisms, where suppliers allocate products based on the size of orders rather than actual demand, creating a feedback loop that amplifies order variability and distorts demand signals throughout the supply chain.
   - **IS-A (parent):** Bullwhip Effect
   - **children:** Phantom Ordering, Shortage Gaming
   - **parts:** Rationing Mechanism, Order Cancellation, Inventory Stockpiling
   - **properties:** impact_on_demand_signals: distorts; motivation: anticipation of supply constraints; outcome: excessive inventory, poor forecasting, and increased costs
   - **aliases:** Shortage Gaming, Order Inflation, Phantom Orders
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

15. **Inventory Overordering**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/OKU-0003`
   - **definition:** Inventory overordering refers to the practice of placing excessively large orders or ordering more frequently than necessary, often due to factors such as order batching, periodic ordering, or anticipation of shortages. This behavior can lead to amplified variability in demand signals throughout the supply chain, contributing to the bullwhip effect. It is commonly driven by economic incentives, such as the cost of transportation or order processing, and can result in excessive inventory levels, inefficiencies, and distorted demand forecasts.
   - **IS-A (parent):** Supply Chain Management
   - **children:** Periodic Ordering, Push Ordering, Shortage Gaming
   - **parts:** Order Batching, Forecast Updating, Price Fluctuation, Rationing
   - **properties:** causes_bullwhip_effect: True; economic_incentives: high; inventory_impact: excessive
   - **aliases:** Overordering, Excessive Ordering, Order Surges
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

### Established causal relations — full CKU records (15 entered the prompt)

1. **`Order Processing Cost` —[amplifies]→ `Production Volatility`**  ·  `Cachon,_GP,_Randall,_T,_Schmidt,_GM/CKU-0005`
   - **mechanism:** Fixed ordering costs lead firms to implement (S, s) policies, which involve batching orders to minimize the frequency of setups or orders. This batching behavior results in production volatility because the aggregate production of multiple firms following (S, s) policies becomes more volatile than their aggregate sales, regardless of the correlation structure of demand. This mechanism is supported by empirical studies and theoretical models in the operations management literature.
   - **conditions:** when firms implement (S, s) policies
   - **direction_confidence:** established
   - **source:** Cachon, GP, Randall, T, Schmidt, GM.pdf

2. **`Product differentiation` —[requires]→ `Order promising`**  ·  `Fleischmann,_B,_Meyr/CKU-0018`
   - **mechanism:** In supply chains with low product differentiation, where products are highly standardized and there is limited scope for customization, order promising becomes a critical task. This is because the ability to differentiate products is limited, and thus the focus shifts to ensuring that orders can be fulfilled reliably and on time. When products are similar across different orders, the challenge of managing customer expectations and ensuring delivery reliability increases, making order promising a key component of supply chain management. This is particularly evident in consumer goods manufacturing, where low product differentiation necessitates precise order promising to avoid delays and maintain customer satisfaction.
   - **conditions:** in supply chains with high product standardization and limited customization
   - **direction_confidence:** established
   - **source:** Fleischmann, B, Meyr.pdf

3. **`Order Lead Time` —[degrades]→ `Order Exaggeration During Shortages`**  ·  `Fleischmann,_B,_Meyr/CKU-0019`
   - **mechanism:** Long order lead times, particularly in assemble-to-order systems, reduce the ability of order promising to rely on actual supply because the availability of components is uncertain and delayed. This uncertainty forces order promising to rely more on planned supply, such as master production schedules, rather than on real-time inventory data. This reliance on planned supply can lead to less accurate or less reliable order commitments, as actual supply may not align with the planned timelines.
   - **conditions:** in assemble-to-order systems with long component supply lead times
   - **direction_confidence:** established
   - **source:** Fleischmann, B, Meyr.pdf

4. **`Production Planning Cycles` —[enables]→ `Build-to-order process`**  ·  `Fleischmann,_B,_Meyr/CKU-0024`
   - **mechanism:** Short planning cycles allow for more frequent replanning, which enables decisions to be postponed until they are necessary. This is because shorter cycles provide more up-to-date information, reducing the need to commit to decisions prematurely. In particular, rolling horizon planning, which is popular in short planning cycles, allows for the freezing of only the first time bucket of the planning horizon, with replanning occurring after this period. This flexibility enables decisions to be delayed until more reliable information becomes available, especially in event-driven planning scenarios where decisions are made in response to critical events such as machine breakdowns or demand changes.
   - **conditions:** when planning cycles are short and replanning is frequent
   - **direction_confidence:** established
   - **source:** Fleischmann, B, Meyr.pdf

5. **`Customer Order Path` —[enables]→ `Economies of Scale in Facility Costs`**  ·  `Fleischmann,_B,_Meyr/CKU-0043`
   - **mechanism:** Simultaneous decisions on flows between facilities and to customers enable the optimization of variable flow costs and fixed facility costs by ensuring that the quantities to be supplied, produced, and shipped are aligned with the locational decisions. This alignment allows for the consideration of both quantitative financial values (such as minimizing costs) and qualitative locational factors (such as political stability and infrastructure), which are essential for achieving an efficient and effective supply network design.
   - **conditions:** in supply chain planning contexts where locational decisions are made
   - **direction_confidence:** established
   - **source:** Fleischmann, B, Meyr.pdf

6. **`Resource requirements` —[degrades]→ `Inventory Overordering`**  ·  `Fleischmann,_B,_Meyr/CKU-0073`
   - **mechanism:** Insufficient assembly capacity leads to an inability to handle orders in a timely manner, resulting in unrealistic delivery dates. This occurs because order promising in computer assembly relies heavily on planned supply rather than actual supply, and when assembly capacity is insufficient, the system cannot effectively allocate planned stock to orders, leading to delays and unrealistic commitments. This is exacerbated by long and unreliable supplier lead times, which further complicate the ability to meet customer demand within expected timeframes.
   - **conditions:** during order promising in computer assembly
   - **direction_confidence:** established
   - **source:** Fleischmann, B, Meyr.pdf

7. **`ATP allocation` —[enables]→ `Order promising`**  ·  `Fleischmann,_B,_Meyr/CKU-0074`
   - **mechanism:** The allocation of ATP quantities enables order promising by providing the necessary information to decide whether current orders can be confirmed for the customer’s requested date or must be delayed or refused. ATP quantities are used to determine the availability of materials, finished products, and capacity, which is essential for confirming orders. In addition, ATP quantities are decomposed into shares for customer groups based on sales channel, sales volume, region, etc., allowing for more sophisticated allocation rules that consider specific priorities for different customer classes. This ensures that orders are not simply handled on a first-come-first-served basis, which is usually undesired.
   - **conditions:** when ATP quantities are used for order promising
   - **direction_confidence:** established
   - **source:** Fleischmann, B, Meyr.pdf

8. **`Linear Program` —[enables]→ `Order promising`**  ·  `Fleischmann,_B,_Meyr/CKU-0076`
   - **mechanism:** LP models enable the optimization of order promising by formulating the problem as a network flow optimization task. These models consider open orders, their quantities, and desired delivery dates, along with available ATP alternatives and their quantities and dates. The models use variables to represent the amount of each order covered by each ATP alternative, and they minimize the total cost associated with the alternatives. This allows for the allocation of ATP quantities to orders in a way that considers customer priorities, avoids the "rationing game" effect, and ensures that orders are fulfilled in a manner that balances capacity, material availability, and customer service requirements.
   - **conditions:** when used in conjunction with allocation rules and hierarchical optimization
   - **direction_confidence:** established
   - **source:** Fleischmann, B, Meyr.pdf

9. **`Customer Order Path` —[enables]→ `Risk Detection`**  ·  `Gunasekaran,_A,_Patel,_C,_McGaughey,_RE/CKU-0006`
   - **mechanism:** By analyzing the customer order path, it is possible to determine the time spent in different channels. This analysis allows for the identification of non-value adding activities, which can then be addressed to improve supply chain efficiency.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Gunasekaran, A, Patel, C, McGaughey, RE.pdf

10. **`Flexibility of delivery systems` —[enables]→ `Customer Order Path`**  ·  `Gunasekaran,_A,_Patel,_C,_McGaughey,_RE/CKU-0016`
   - **mechanism:** Flexibility in delivery options allows customers to have agreed place, agreed mode of delivery, and agreed upon customised packaging. This type of flexibility can influence the decision of customers to place orders, as it meets individual customer demands and enhances customer satisfaction. Flexibility in delivery systems is considered a critical factor in supply chain competition and is directly linked to customer service levels and perceived product value.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Gunasekaran, A, Patel, C, McGaughey, RE.pdf

11. **`limited capacity availability at machines → scheduling robustness` —[causes]→ `Order Processing Cost`**  ·  `Gunasekaran,_A,_Patel,_C,_McGaughey,_RE/CKU-0028`
   - **mechanism:** A change in capacity has a major effect on cost associated with inventory and order processing. This is because capacity directly influences the level of activities in a supply chain, impacting flexibility, leadtime, and deliverability. When capacity changes, it can lead to adjustments in inventory levels, which in turn affect the costs related to holding inventory and processing orders. These adjustments may result in increased or decreased inventory turnover, storage costs, and order processing expenses.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Gunasekaran, A, Patel, C, McGaughey, RE.pdf

12. **`Order Processing Cost` —[causes]→ `Total Logistics Cost`**  ·  `Gunasekaran,_A,_Patel,_C,_McGaughey,_RE/CKU-0031`
   - **mechanism:** Information processing cost, which includes costs associated with order entry, order follow/updating, discounts, and invoicing, is identified as the largest contributor to total logistics cost. This is supported by survey results from various industries and studies such as those by Stewart (1995), which highlight the significant role of information processing in logistics. Modern information technology enhances the integration of supply chains by providing timely, accurate, and reliable information, further emphasizing the impact of information processing on total logistics cost.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Gunasekaran, A, Patel, C, McGaughey, RE.pdf

13. **`Echelon Inventory` —[prevents]→ `Order promising`**  ·  `Lee,_H,_Whang,_S/CKU-0010`
   - **mechanism:** When the echelon inventory position at a site exceeds the order-up-to level, the system is designed such that no additional order is issued. This is because the inventory position is already sufficient to meet demand and any further orders would lead to excess inventory, increasing holding costs. The optimal policy, as characterized by Clark and Scarf (1960), dictates that orders are only issued when the echelon inventory position is below the order-up-to level, ensuring efficient inventory management and minimizing costs.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Lee, H, Whang, S.pdf

14. **`Order Batching` —[causes]→ `Shortage Reimbursement`**  ·  `Lee,_H,_Whang,_S/CKU-0014`
   - **mechanism:** When a downstream manager fails to deliver the full ordered quantity to an upstream manager, the upstream manager incurs a loss due to the unmet demand. To mitigate this, the downstream manager reimburses the upstream manager for the shortage. This reimbursement covers the expected loss to the upstream manager, which includes the cost of the unfulfilled order and any associated penalties. The mechanism ensures that the downstream manager is financially responsible for the consequences of their failure to deliver, thereby aligning their incentives with those of the upstream manager and promoting better inventory management across the supply chain.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Lee, H, Whang, S.pdf

15. **`Order Batching` —[causes]→ `Bullwhip Effect`**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/CKU-0003`
   - **mechanism:** Order batching contributes to the bullwhip effect by amplifying variability in demand signals as they move up the supply chain. When companies batch orders periodically (e.g., weekly, monthly), they accumulate demand before placing an order with their supplier. This leads to erratic order patterns, where demand surges are more pronounced than actual consumption patterns. The variability is further amplified when multiple customers place orders at the same time, causing overlapping order cycles and increasing the magnitude of demand fluctuations. This results in distorted information that propagates through the supply chain, ultimately leading to the bullwhip effect.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** —

### Epistemic (hedged) causal relations — full ECKU records (15 entered the prompt)

*The synthesizer received only the relation line + confidence for these; the **basis/mechanism and conditions below were NOT sent** — shown here for completeness.*

1. **`Order Exaggeration During Shortages` —[amplifies]→ `Production Volatility`**  ·  confidence: **suggests**  ·  `Cachon,_GP,_Randall,_T,_Schmidt,_GM/ECKU-0007`
   - **basis/mechanism** ⟨not sent⟩**:** Shortage gaming, which refers to the behavior of firms in supply chains when they anticipate potential shortages and adjust their ordering or production strategies accordingly, can amplify production volatility. This occurs because firms may overreact to perceived shortages by increasing orders or production, leading to greater fluctuations in production levels. However, this relationship is not universally observed, as the presence of predictable seasonality can mitigate the bullwhip effect by encouraging production smoothing. The evidence for this mechanism is indirect and based on theoretical considerations and limited empirical findings, as the study acknowledges that the bullwhip effect is not widespread in the U.S. economy and that other factors, such as capacity constraints and inventory management, may also play a role.
   - **conditions** ⟨not sent⟩**:** in supply chains where predictable seasonality is not present
   - **source:** Cachon, GP, Randall, T, Schmidt, GM.pdf

2. **`Demand-Stealing Effect` —[causes]→ `Inventory Overordering`**  ·  confidence: **establishes**  ·  `Cachon,_GP/ECKU-0012`
   - **basis/mechanism** ⟨not sent⟩**:** The demand-stealing effect occurs when each retailer ignores the fact that increasing their own order quantity reduces the demand faced by other retailers. This leads to an overestimation of the demand that each retailer can serve, resulting in an increase in the total order quantity across all retailers. This effect is particularly pronounced in models where demand is allocated proportionally to the retailers' inventory levels, as each retailer assumes that their increased order quantity will not significantly impact the demand faced by their competitors.
   - **conditions** ⟨not sent⟩**:** when retailers compete and face substitutable products
   - **source:** Cachon, GP.pdf

3. **`Destructive Competition` —[degrades]→ `Inventory Overordering`**  ·  confidence: **establishes**  ·  `Cachon,_GP/ECKU-0013`
   - **basis/mechanism** ⟨not sent⟩**:** Destructive competition occurs when retailers anticipate potential losses from deep discounting during low-demand periods and respond by curtailing their inventory purchases. This leads to a reduction in retailer order quantities below the supply chain optimal level. The supplier must then implement mechanisms such as resale price maintenance or buyback contracts to prevent deep discounting and alleviate the problem caused by destructive competition.
   - **conditions** ⟨not sent⟩**:** when demand is uncertain and the retail price is set to clear the market
   - **source:** Cachon, GP.pdf

4. **`Order promising` —[amplifies]→ `High-low pricing`**  ·  confidence: **suggests**  ·  `Fleischmann,_B,_Meyr/ECKU-0007`
   - **basis/mechanism** ⟨not sent⟩**:** Online order promising becomes increasingly important in high price segments due to the need for precise and timely delivery of customized products. In these segments, customers often expect immediate confirmation of orders and have higher expectations for delivery reliability. The complexity of supply chains in high price segments, including long lead times and the need for configuration checks, necessitates sophisticated order promising systems that can handle prioritization of customer classes and allocate available-to-promise (ATP) quantities effectively. This is especially critical in environments where forecast accuracy is lower and supply chain flexibility is limited, making online order promising a key factor in maintaining customer satisfaction and operational efficiency.
   - **conditions** ⟨not sent⟩**:** in supply chains with long product life cycles and high product customization
   - **source:** Fleischmann, B, Meyr.pdf

5. **`Fixed configuration supply chain` —[enables]→ `Customer Order Path`**  ·  confidence: **suggests**  ·  `Fleischmann,_B,_Meyr/ECKU-0015`
   - **basis/mechanism** ⟨not sent⟩**:** Fixed configurations allow for preliminary assignment to a respective customer order, which can be changed in the short run. This flexibility is important in supply chain management, as it enables adjustments to orders based on changing conditions or priorities. However, such changes are typically not desirable due to the potential impact on production planning and resource allocation.
   - **conditions** ⟨not sent⟩**:** in the short run
   - **source:** Fleischmann, B, Meyr.pdf

6. **`ATP Calculation` —[enables]→ `Customer Order Path`**  ·  confidence: **suggests**  ·  `Fleischmann,_B,_Meyr/ECKU-0033`
   - **basis/mechanism** ⟨not sent⟩**:** The transformation from forecasted ATP quantities to real customer orders occurs within the demand fulfillment process, where ATP information is used to decide on current orders, whether they can be confirmed for the customer’s requested date or have to be delayed or refused. This process is influenced by the need to allocate ATP quantities considering customer priorities, shortage planning, and the integration of forecasted quantities with actual demand. However, the paper suggests that this transformation is not always straightforward and may require adjustments based on actual demand patterns and supply constraints.
   - **conditions** ⟨not sent⟩**:** in the context of demand fulfillment and ATP modules
   - **source:** Fleischmann, B, Meyr.pdf

7. **`Customer query time` —[enables]→ `Order promising`**  ·  confidence: **suggests**  ·  `Fleischmann,_B,_Meyr/ECKU-0056`
   - **basis/mechanism** ⟨not sent⟩**:** A longer response time allows for the collection of arriving orders and their simultaneous confirmation in intervals, such as once a day. This approach enables more efficient allocation of available-to-promise (ATP) quantities and reduces the risk of first-come-first-served prioritization, which is typically undesired. The mechanism is supported by the paper's discussion of how a longer response time facilitates the use of more sophisticated rules for order promising, such as defining shares for customer groups and using these shares to allocate ATP quantities in a way that considers customer priorities.
   - **conditions** ⟨not sent⟩**:** when the answer to an order is not expected immediately
   - **source:** Fleischmann, B, Meyr.pdf

8. **`Rationing` —[enables]→ `Order promising`**  ·  confidence: **supports**  ·  `Fleischmann,_B,_Meyr/ECKU-0058`
   - **basis/mechanism** ⟨not sent⟩**:** Hierarchical customer group allocation allows for the decomposition of available ATP quantities into shares for different customer groups based on predefined rules. This enables more sophisticated order promising by allowing prioritization of certain customer groups, enabling the use of advanced allocation rules that avoid the "rationing game" effect and support better demand fulfillment. This approach is supported by the use of LP models that optimize the allocation of ATP quantities to orders, considering both customer priorities and operational constraints.
   - **conditions** ⟨not sent⟩**:** in supply chain planning contexts where customer groups differ by sales channel, sales volume, region, etc.
   - **source:** Fleischmann, B, Meyr.pdf

9. **`Capacity To Promise (CTP)` —[enables]→ `Order promising`**  ·  confidence: **supports**  ·  `Fleischmann,_B,_Meyr/ECKU-0064`
   - **basis/mechanism** ⟨not sent⟩**:** Rule-based consumption of ATP (Available to Promise) and CTP (Capable to Promise) quantities enables support for order promising by providing structured decision-making frameworks. These rules decompose ATP and CTP quantities into shares for different customer groups based on factors like sales channel, sales volume, and region. This allows for prioritization of orders according to predefined rules, avoiding a first-come-first-served approach. Additionally, rules for shortage planning and allocation ensure that orders are fulfilled in a way that balances customer priorities, minimizes delays, and avoids the "rationing game" effect. This mechanism is supported by the use of linear programming (LP) and mixed-integer programming (MIP) models in advanced planning systems (APS) to optimize order promising and repromising.
   - **conditions** ⟨not sent⟩**:** in make-to-order situations with complex 'make' processes and when integrated into PP&S function
   - **source:** Fleischmann, B, Meyr.pdf

10. **`Customer Order Path` —[enables]→ `Economies of Scale in Facility Costs`**  ·  confidence: **suggests**  ·  `Gunasekaran,_A,_Patel,_C,_McGaughey,_RE/ECKU-0007`
   - **basis/mechanism** ⟨not sent⟩**:** Simultaneous decisions on flows between facilities and to customers allow for a more integrated approach to managing supply chain operations. This integration helps in aligning the decisions related to resource allocation, inventory management, and distribution, which in turn reduces both variable flow costs (such as transportation and movement costs) and fixed facility costs (such as those associated with plant and equipment). By considering these flows together, organizations can identify inefficiencies and implement strategies that lead to cost reductions and improved performance.
   - **conditions** ⟨not sent⟩**:** None
   - **source:** Gunasekaran, A, Patel, C, McGaughey, RE.pdf

11. **`production smoothing` —[amplifies]→ `Order variability`**  ·  confidence: **establishes**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/ECKU-0003`
   - **basis/mechanism** ⟨not sent⟩**:** Exponential smoothing is a demand forecasting technique that continuously updates future demand estimates based on new data. When used in supply chains with long lead times, this method incorporates safety stock calculations, which are updated using the smoothing technique. As a result, the variability in orders placed by upstream suppliers increases significantly compared to the original demand data. This amplified variability contributes to the bullwhip effect, as each stage in the supply chain reacts to the smoothed and updated forecasts, leading to even greater fluctuations in order quantities further up the chain.
   - **conditions** ⟨not sent⟩**:** when used in demand forecasting with long lead times
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

12. **`Safety stock planning (SSP)` —[amplifies]→ `Order variability`**  ·  confidence: **establishes**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/ECKU-0004`
   - **basis/mechanism** ⟨not sent⟩**:** Safety stock is maintained to buffer against uncertainties in demand and supply, but it can amplify variability in orders as they move up the supply chain. When companies use safety stock to adjust their orders based on forecasted demand, the variability in these orders increases due to the smoothing techniques applied to forecast future demand. This amplified variability is further exacerbated by long lead times, which necessitate larger safety stock levels, leading to even greater fluctuations in order quantities over time.
   - **conditions** ⟨not sent⟩**:** long lead times in the supply chain
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

13. **`Order Batching` —[enables]→ `Operational Efficiency`**  ·  confidence: **supports**  ·  `Lee,_HL,Padmanabhan,_V,_Whang,_S/ECKU-0017`
   - **basis/mechanism** ⟨not sent⟩**:** Mixed-SKU ordering allows for the consolidation of multiple products from the same manufacturer into a single truckload, which reduces the need for multiple trips and optimizes the use of transportation resources. This approach preserves transportation efficiency by maintaining frequent delivery schedules without increasing the number of truckloads. For example, P&G offers discounts to distributors that order mixed-SKU loads, and manufacturers can prepare and ship mixed SKUs to distributors' warehouses, which are ready to deliver to stores. This method is also used in composite distribution for fresh produce and chilled products, where temperature-controlled compartments allow multiple products to be transported on the same truck, further enhancing efficiency.
   - **conditions** ⟨not sent⟩**:** when companies use mixed-SKU loads in transportation
   - **source:** Lee, HL,Padmanabhan, V, Whang, S.pdf

14. **`Fill Rate` —[degrades]→ `Order lateness`**  ·  confidence: **suggests**  ·  `Lee,_HL,_Billington,_C/ECKU-0003`
   - **basis/mechanism** ⟨not sent⟩**:** Conventional fill rate measures focus on the percentage of orders completed on time, but they do not account for the degree of lateness in the remaining orders. This can lead to misleading performance evaluations, as two supply chains with the same fill rate may differ significantly in how promptly they handle late orders. For example, a 90% fill rate does not indicate whether the remaining 10% of orders are only slightly delayed or significantly late. This inadequacy can result in poor operational insights and suboptimal service to customers.
   - **conditions** ⟨not sent⟩**:** when measuring customer service performance in supply chains
   - **source:** Lee, HL, Billington, C.pdf

15. **`Backorder profile` —[prevents]→ `Order lateness`**  ·  confidence: **suggests**  ·  `Lee,_HL,_Billington,_C/ECKU-0015`
   - **basis/mechanism** ⟨not sent⟩**:** The failure to track backorder profiles—such as the number of backorders that are one week late, two weeks late, etc.—prevents accurate assessment of lateness severity. This lack of detailed tracking makes it difficult to identify which orders are significantly delayed and to prioritize corrective actions. As a result, companies may not be able to effectively manage or mitigate the impact of order lateness on customer satisfaction and operational efficiency.
   - **conditions** ⟨not sent⟩**:** when supply chain operations lack detailed tracking of backorder timelines
   - **source:** Lee, HL, Billington, C.pdf

### Synthesis generated from this cluster

*(gemma4:31b, temperature 0. Prompt asks for a 3–5 sentence community report that names the theme, describes the causal structure, and preserves the epistemic register — confident language for CKUs, calibrated language for ECKUs.)*

> This cluster focuses on the dynamics of order management and its impact on supply chain stability, specifically regarding the bullwhip effect and fulfillment processes. It is established that order batching causes both the bullwhip effect and shortage reimbursement, while order processing costs directly cause total logistics costs and amplify production volatility. The evidence establishes that production smoothing and safety stock planning amplify order variability, whereas it is suggested that order exaggeration during shortages may also contribute to production volatility. Furthermore, while certain mechanisms like ATP allocation and linear programming are established as enablers of order promising, other relationships—such as the influence of rationing or CTP on order promising—are supported but not definitively proven.

---

## Example 2 · Coordination & collaboration mechanisms — cluster `SET-14`

**Set-cover chose these 15 concepts as one covering set** (greedy max-coverage over the causal graph; a set is a seed concept plus its ≤3-hop, node-embedding cosine ≥ 0.45 causal neighbourhood, capped at 15 members):

> Coordination  ·  Coordination Contract  ·  Supply Chain Coordination  ·  Inter-company collaboration  ·  Material and Resource Release Coordination  ·  Intra-company collaboration  ·  Strategic Alignment of Objectives  ·  Planning activities  ·  Collaborative strength  ·  Interrelationships in Supply Chain Management  ·  Strategic Supply Chain Activity  ·  scientific collaboration analysis  ·  Contingency Theory in supply chain integration  ·  commonality optimization  ·  centralized system

> [!NOTE]
> **What the synthesizer actually received.** The prompt contained the concept list, each OKU **definition truncated to 200 chars**, up to 15 CKU lines as `cause →[relation]→ effect (mechanism: first 140 chars)`, and up to 15 ECKU lines as `cause →[relation]→ effect (confidence: X)` **with no mechanism/basis**. The records below give the *complete* KU content — everything the synthesizer saw, un-truncated, plus the fields it never saw (full mechanisms, conditions, hierarchy, provenance).

### Concept members — full OKU records (15)

1. **Coordination**  ·  `Lee,_HL,_Billington,_C/OKU-0058`
   - **definition:** Coordination refers to the synchronized and effective collaboration among different parts of an organization or supply chain to achieve a common goal. It is essential for ensuring that multiple divisions or entities work together seamlessly, avoiding delays, unnecessary costs, and inefficiencies. Poor coordination can lead to excessive delays, inventory buildup, and misaligned resource allocation.
   - **IS-A (parent):** Organizational Process
   - **children:** Merging Center Coordination, Global Supply Chain Coordination, Intra-company Collaboration, Inter-company Collaboration
   - **parts:** Target Date Setting, Resource Allocation, Inventory Control, Decoupling Point, Anticipative Processes, Reactive Processes
   - **properties:** importance: high; impact_of_failure: excessive delays, poor customer service, increased costs; integration_type: intra-organizational and inter-organizational; power_distribution: significant in inter-organizational supply chains; collaboration_scope: includes forecasting, demand planning, and APS
   - **aliases:** Synchronization, Collaborative Effort, Supply Chain Integration, Collaborative Planning
   - **source:** Lee, HL, Billington, C.pdf

2. **Coordination Contract**  ·  `Cachon,_GP/OKU-0016`
   - **definition:** A coordination contract is a formal agreement between firms in a supply chain that aligns their incentives to achieve optimal supply chain performance. These contracts ensure that the actions of one firm (e.g., ordering quantity or pricing decisions) do not lead to suboptimal outcomes for the entire supply chain. Coordination contracts can take various forms, such as buyback contracts, revenue-sharing contracts, quantity-flexibility contracts, sales-rebate contracts, and quantity-discount contracts, and they often involve transfer payments or contingent parameters to align interests.
   - **IS-A (parent):** Supply Chain Contract
   - **children:** Buyback Contract, Revenue-Sharing Contract, Quantity-Flexibility Contract, Sales-Rebate Contract, Quantity-Discount Contract
   - **parts:** Transfer Payment, Contingent Parameters, Profit Allocation Mechanism
   - **properties:** purpose: Align incentives between supply chain participants; flexibility: Can be adjusted to allow for arbitrary profit allocation; compliance_regime: Influences the effectiveness of the contract
   - **aliases:** Supply Chain Coordination Agreement, Contract for Supply Chain Coordination
   - **source:** Cachon, GP.pdf

3. **Supply Chain Coordination**  ·  `Cachon,_GP/OKU-0001`
   - **definition:** Supply Chain Coordination refers to the process of aligning the actions and incentives of supply chain members—such as suppliers, manufacturers, and retailers—to achieve optimal performance across the entire supply chain. This is typically accomplished through contracts that establish transfer payments, which align individual firm objectives with the overall supply chain objective. Coordination ensures that decisions such as order quantities, pricing, and inventory levels are made in a way that maximizes total supply chain profit rather than individual firm profit.
   - **IS-A (parent):** Supply Chain Management
   - **children:** Newsvendor Coordination, Multi-Retailer Coordination, Price-Dependent Demand Coordination, Inventory Rebalancing Coordination, Collaborative Planning, Forecasting and Replenishment (CPFR), Service Supply Chain Coordination
   - **parts:** Contracts, Transfer Payments, Inventory Policies, Pricing Strategies, Supply Chain Intelligence, Supply Chain Risk Register, Supply Chain Event Management (SCEM), Human Labour, Service Delivery Systems, Customer-Server Interaction, Service Requirements, Financial Flow, Capacity Management, Flexibility of Resources, Information Flows, Service Performance, Cash Flow Management
   - **properties:** coordination_mechanism: contract-based; objective: maximize total supply chain profit; collaboration_mechanism: information-sharing based; risk_management_priority: high; knowledge_types: Strategic, Tactical, Operational; service_nature: bidirectional; human_involvement: high; service_delivery_phase: co-production; service_customization: high; service_output_variability: high; integration_level: triadic; service_chain_type: hub-based; service_chain_size: smaller; service_chain_robustness: high; service_chain_responsiveness: high
   - **aliases:** Supply Chain Alignment, Supply Chain Synchronization, Supply Chain Community, Service Supply Chain Alignment, Service Supply Chain Synchronization, Service Supply Chain Integration
   - **source:** Cachon, GP.pdf

4. **Inter-company collaboration**  ·  `Fleischmann,_B,_Meyr/OKU-0135`
   - **definition:** Inter-company collaboration refers to the cooperative efforts between legally separate organizations to achieve shared planning and operational goals. It involves the exchange of information and coordination of activities across company boundaries, often to improve forecasting, production planning, and supply chain management. This type of collaboration is particularly important in supply chains where multiple companies work together to manage demand, production capacity, and resource allocation.
   - **IS-A (parent):** Collaboration
   - **children:** Intra-company collaboration, Inter-organizational collaboration
   - **parts:** Information sharing, Joint planning processes, Coordination mechanisms
   - **properties:** trust_level: high; confidentiality: required
   - **aliases:** Inter-organizational collaboration, Cross-company collaboration
   - **source:** Fleischmann, B, Meyr.pdf

5. **Material and Resource Release Coordination**  ·  `de_Kok,_AG,_Fransoo,_JC/OKU-0003`
   - **definition:** Material and Resource Release Coordination refers to the process of synchronizing the timing and quantities of material and resource releases in a supply chain to ensure that customer service constraints are met while minimizing costs. This coordination takes into account both material constraints (such as availability of items) and resource constraints (such as capacity availability), and ensures that release decisions are made in a way that respects lead times, processing times, and the interdependencies between different parts of the supply chain.
   - **IS-A (parent):** Supply Chain Operations Planning
   - **children:** Material Release Coordination, Resource Release Coordination
   - **parts:** Material Constraints, Resource Constraints, Lead Time Calculations, Inventory Balance Equations
   - **properties:** coordination_type: operational; planning_horizon: multi-period; focus: supply chain execution
   - **aliases:** SCOP Coordination, Supply Chain Release Coordination
   - **source:** de Kok, AG, Fransoo, JC.pdf

6. **Intra-company collaboration**  ·  `Fleischmann,_B,_Meyr/OKU-0146`
   - **definition:** Intra-company collaboration refers to the process of integrating and coordinating activities across different departments or units within a single organization to improve decision-making, planning, and operational efficiency. This includes sharing information between functional areas such as sales, production, and procurement, and ensuring that each unit contributes relevant data to planning processes. It is particularly important in forecasting and advanced planning systems (APS), where collaboration helps to create more accurate and comprehensive demand forecasts.
   - **IS-A (parent):** Collaboration
   - **children:** Intra-organizational supply chain, Collaborative forecasting
   - **parts:** Sales units, Production units, Procurement units, Planning teams
   - **properties:** purpose: Improve accuracy of demand forecasts and planning; scope: Internal to the company; challenges: Ensuring information contribution and avoiding overlap with planning results
   - **aliases:** Internal collaboration, Intra-organizational coordination
   - **source:** Fleischmann, B, Meyr.pdf

7. **Strategic Alignment of Objectives**  ·  `Carter,_CR,_Rogers,_DS/OKU-0072`
   - **definition:** Strategic Alignment of Objectives refers to the process by which an organization ensures that its internal resources, capabilities, and knowledge are effectively coordinated with its external opportunities and threats to achieve long-term economic sustainability. This alignment involves leveraging heterogeneous and non-mobile resources, such as knowledge, human capital, and organizational learning, to develop strategies that enhance efficiency and effectiveness. It also includes integrating social and environmental considerations into supply chain operations to create competitive advantages that are difficult to imitate.
   - **IS-A (parent):** Strategic Management
   - **children:** Resource-Based View, Knowledge-Based View, Learning Organization
   - **parts:** Internal Resources, Organizational Capabilities, Knowledge Management, Supply Chain Integration
   - **properties:** sustainability_impact: high; resource_mobility: low; integration_level: high
   - **aliases:** Strategic Resource Alignment, Objective Coordination
   - **source:** Carter, CR, Rogers, DS.pdf

8. **Planning activities**  ·  `de_Kok,_AG,_Fransoo,_JC/OKU-0006`
   - **definition:** Planning activities are administrative tasks required to enable manufacturing or transportation activities to occur. These activities include process planning, transportation contracting, and creation of purchase orders. They can be executed in parallel with manufacturing and transportation activities and may significantly influence the overall supply chain throughput time, especially in scenarios involving price negotiations, demand forecasting, or obtaining letters of credit before manufacturing begins.
   - **IS-A (parent):** Supply chain activities
   - **children:** Supply chain planning, Resource planning, Demand planning
   - **parts:** Process planning, Transportation contracting, Purchase order creation, Negotiation of price, Acquisition of demand information, Letter of credit acquisition
   - **properties:** impact_on_throughput_time: significant; execution_parallelism: possible; dependency_on_other_activities: True
   - **aliases:** Administrative activities, Supply chain coordination activities
   - **source:** de Kok, AG, Fransoo, JC.pdf

9. **Collaborative strength**  ·  `Younis,_H,_Wuni,_IY/OKU-0087`
   - **definition:** Collaborative strength refers to the level of interaction and cooperation between researchers or countries in academic publishing, typically measured by the frequency and intensity of co-authorship or joint research efforts. It reflects how actively individuals or nations engage in collaborative work within a specific research domain.
   - **IS-A (parent):** Research collaboration
   - **children:** Author collaboration, International collaboration
   - **parts:** Co-authorship network, Collaboration frequency, Cluster analysis
   - **properties:** measurement_basis: frequency of co-authorship; visualization_tool: VOSviewer
   - **aliases:** Collaboration intensity, Research partnership strength
   - **source:** Younis, H, Wuni, IY.pdf

10. **Interrelationships in Supply Chain Management**  ·  `Carter,_CR,_Rogers,_DS/OKU-0003`
   - **definition:** Interrelationships in Supply Chain Management refer to the complex, systemic, and strategic coordination of business functions and processes across organizations within a supply chain. These interrelationships involve the integration of social, environmental, and economic goals to achieve long-term performance improvements for individual companies and the supply chain as a whole. They are grounded in theoretical frameworks that explain how factors such as resource dependence, transaction costs, population ecology, and the resource-based view of the firm influence supply chain dynamics and sustainability.
   - **IS-A (parent):** Supply Chain Management
   - **children:** Sustainable Supply Chain Management, Strategic Supply Chain Coordination
   - **parts:** Resource Dependence, Transaction Cost Economics, Population Ecology, Resource-Based View of the Firm, Vertical Coordination, Risk Management, Supply Chain Resiliency
   - **properties:** theoretical_basis: Integration of resource dependence theory, transaction cost economics, population ecology, and the resource-based view of the firm; focus: Strategic, transparent integration of social, environmental, and economic goals
   - **aliases:** Interorganizational Relationships in Supply Chains, Supply Chain Interdependencies
   - **source:** Carter, CR, Rogers, DS.pdf

11. **Strategic Supply Chain Activity**  ·  `Gunasekaran,_A,_Patel,_C,_McGaughey,_RE/OKU-0033`
   - **definition:** Strategic Supply Chain Activity refers to the high-level processes and initiatives within a supply chain that are designed to achieve long-term organizational goals, such as enhancing competitiveness, improving customer satisfaction, and optimizing resource utilization. These activities involve planning, sourcing, manufacturing, and delivering products or services in a coordinated manner, often requiring cross-functional collaboration, supplier partnerships, and strategic decision-making to ensure alignment with broader business objectives.
   - **IS-A (parent):** Supply Chain Management
   - **children:** Plan Activity, Source Activity, Make/Assemble Activity, Deliver Activity
   - **parts:** Cross-functional Teams, Supplier Partnerships, Strategic Alliances, Performance Measurement Systems, Inventory Management, Customer Service Processes
   - **properties:** strategic_focus: long-term goals and competitiveness; integration_level: high (across functions and with external partners); measurement_levels: strategic, tactical, operational
   - **aliases:** Strategic Supply Chain Processes, Strategic Supply Chain Operations
   - **source:** Gunasekaran, A, Patel, C, McGaughey, RE.pdf

12. **scientific collaboration analysis**  ·  `Younis,_H,_Wuni,_IY/OKU-0018`
   - **definition:** Scientific collaboration analysis is the study of how researchers, institutions, and countries work together in producing academic research. It involves examining patterns of co-authorship, co-citation, and collaboration networks to understand the dynamics of knowledge exchange, innovation transfer, and research productivity. This analysis helps identify key contributors, influential research areas, and global trends in scientific research.
   - **IS-A (parent):** scientometric analysis
   - **children:** co-authorship network analysis, country collaboration analysis, institutional collaboration analysis
   - **parts:** co-authorship networks, country collaboration networks, keyword co-occurrence networks, citation networks, geospatial networks
   - **properties:** analysis_tool: VOSviewer; data_source: Scopus; visualization_methods: maps, networks
   - **aliases:** scientometric collaboration analysis, research collaboration mapping
   - **source:** Younis, H, Wuni, IY.pdf

13. **Contingency Theory in supply chain integration**  ·  `Choudhury,_TT/OKU-0018`
   - **definition:** Contingency Theory in supply chain integration refers to a framework that explains how the effectiveness of internal and external integration within a supply chain depends on specific contextual factors and circumstances. It highlights the interrelationships between internal integration (coordination within an organization) and external integration (coordination between different organizations in the supply chain) and how these relationships influence operational performance in both product and service supply chains.
   - **IS-A (parent):** Contingency Theory
   - **children:** Internal Integration, External Integration
   - **parts:** Internal coordination mechanisms, External coordination mechanisms, Contextual factors
   - **properties:** application_domain: product and service supply chains; focus: operational performance
   - **aliases:** Contingency framework in supply chain integration, Contingency model for supply chain coordination
   - **source:** Choudhury, TT.pdf

14. **commonality optimization**  ·  `Swaminathan,_JM,_Lee,_HL/OKU-0048`
   - **definition:** Commonality optimization refers to the strategic design and management of product components to maximize the benefits of using common parts across different product variants, while balancing the costs associated with standardization. This approach considers factors such as demand correlation, inventory savings, production costs, and the trade-offs between commonality and postponement. It aims to reduce inventory costs and improve flexibility in production by standardizing components where beneficial, while also accounting for the potential drawbacks of high commonality costs or low profit differentials between products.
   - **IS-A (parent):** product design strategy
   - **children:** component commonality, postponement strategy
   - **parts:** inventory management, cost analysis, demand forecasting
   - **properties:** cost_balance: trade-off between standardization costs and inventory savings; demand_correlation: influences the value of commonality; profit_differential: affects the optimality of commonality
   - **aliases:** component standardization, commonality strategy
   - **source:** Swaminathan, JM, Lee, HL.pdf

15. **centralized system**  ·  `Swaminathan,_JM,_Lee,_HL/OKU-0064`
   - **definition:** A centralized system is a type of inventory management system where inventory is stored only in the finished goods form, as opposed to a decentralized system where inventory is stored at each point of differentiation as well as at the finished goods level. This system extends models with multiple points of differentiation to three stages and considers correlated demand across time periods.
   - **IS-A (parent):** inventory management system
   - **children:** decentralized system
   - **parts:** finished goods inventory
   - **properties:** inventory_storage: only in finished goods form; demand_assumption: correlated demand across time periods; policy: base stock policy and periodic review
   - **aliases:** centralized inventory system
   - **source:** Swaminathan, JM, Lee, HL.pdf

### Established causal relations — full CKU records (15 entered the prompt)

1. **`Inter-company collaboration` —[causes]→ `Bullwhip Effect`**  ·  `Bray,_RL,_Mendelson,_H/CKU-0009`
   - **mechanism:** Aggregating across companies reduces the bullwhip effect because it combines fewer and more similar products compared to aggregating across industries. This leads to a reduction in the variability of demand signals, as stochastic variations across companies largely cancel out during aggregation, whereas seasonal variations do not. This dampening effect is supported by empirical analysis showing that the magnitude of the bullwhip effect decreases as aggregation across companies increases.
   - **conditions:** when combining fewer and more similar products
   - **direction_confidence:** established
   - **source:** —

2. **`Wholesale-Price Contract` —[prevents]→ `Supply Chain Coordination`**  ·  `Cachon,_GP/CKU-0003`
   - **mechanism:** The wholesale-price contract prevents supply chain coordination because the retailer does not order enough inventory to maximize the supply chain’s total profit. This occurs because the retailer ignores the impact of his action on the supplier’s profit, leading to suboptimal order quantities. The supplier’s profit function with a wholesale-price contract is ps(q, ^w(q)) = q(^w(q) - c), and when differentiated with respect to q, it shows that the supplier prefers to charge a higher wholesale price and sell less than the optimal quantity (qo) when n > 1. This misalignment between the supplier’s and retailer’s incentives prevents coordination.
   - **conditions:** when the supplier charges a wholesale price that does not align with the supply chain's optimal profit
   - **direction_confidence:** established
   - **source:** Cachon, GP.pdf

3. **`Buyback Contract` —[enables]→ `Supply Chain Coordination`**  ·  `Cachon,_GP/CKU-0009`
   - **mechanism:** A buyback contract enables supply chain coordination by aligning the retailer's and supplier's incentives through a mechanism that partially offsets the retailer's cost of leftover inventory. This reduces the retailer's need to price aggressively to generate sales, thereby encouraging the retailer to order quantities closer to the supply chain optimal level. When the buyback rate and wholesale price are contingent on the retail price chosen, the contract can fully coordinate the supply chain, even in settings with price-dependent demand.
   - **conditions:** when the buyback contract is structured to align the retailer's and supplier's incentives
   - **direction_confidence:** established
   - **source:** Cachon, GP.pdf

4. **`Revenue-Sharing Contract` —[enables]→ `Supply Chain Coordination`**  ·  `Cachon,_GP/CKU-0010`
   - **mechanism:** A revenue-sharing contract enables supply chain coordination by aligning the incentives of the retailer and the supplier. Under this contract, the retailer shares a portion of the revenue with the supplier, which ensures that the retailer's optimal order quantity and pricing decisions align with the supply chain's overall profit maximization. This is achieved by setting the contract parameters (such as the revenue-sharing fraction) in a way that the retailer's profit function becomes equivalent to the supply chain's profit function. As a result, both the retailer and the supplier are motivated to choose the optimal order quantity and price, leading to supply chain coordination.
   - **conditions:** when the contract parameters are set appropriately and there are no goodwill costs
   - **direction_confidence:** established
   - **source:** Cachon, GP.pdf

5. **`Quantity-Flexibility Contract` —[prevents]→ `Supply Chain Coordination`**  ·  `Cachon,_GP/CKU-0011`
   - **mechanism:** The quantity-flexibility contract depends on the demand distribution, which means that the supplier needs to know the retailer's demand distribution to coordinate the supply chain. In contrast, other contracts like revenue-sharing do not require this information. This dependency on demand distribution prevents the quantity-flexibility contract from being used in situations where the supplier lacks this information, thereby preventing supply chain coordination in such cases.
   - **conditions:** when the supplier lacks information regarding the demand distribution
   - **direction_confidence:** established
   - **source:** Cachon, GP.pdf

6. **`Sales-Rebate Contract` —[prevents]→ `Supply Chain Coordination`**  ·  `Cachon,_GP/CKU-0012`
   - **mechanism:** The sales-rebate contract prevents supply chain coordination when used alone because it causes the retailer to exert too much effort, leading to excessive incentives to increase sales. This is counteracted by combining the sales-rebate contract with a buyback contract, which reduces the retailer’s incentive to exert effort, thereby enabling coordination.
   - **conditions:** when used alone
   - **direction_confidence:** established
   - **source:** Cachon, GP.pdf

7. **`Information asymmetry` —[causes]→ `Coordination`**  ·  `Cachon,_GP/CKU-0033`
   - **mechanism:** Asymmetric information occurs when at least one firm in the supply chain lacks important information that another firm possesses. This lack of information leads to coordination failure because firms cannot make decisions based on the full picture of the supply chain. Coordination failure is not due to incentive conflicts alone but is exacerbated by the inability of one firm to evaluate the optimal policy due to incomplete information. In practice, full information is rare, especially in complex and geographically dispersed supply chains, which makes asymmetric information a common cause of coordination failure.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Cachon, GP.pdf

8. **`supplier builds k ¼ qi` —[enables]→ `Supply Chain Coordination`**  ·  `Cachon,_GP/CKU-0037`
   - **mechanism:** When the supplier builds exactly the quantity qi ordered by the manufacturer and defers production until after receiving the final order, it aligns the supplier's production with the actual demand realization. This eliminates the risk of overproduction or underproduction, ensuring that the supply chain operates efficiently. By matching production to the final order quantity, the supplier ensures that the manufacturer can meet demand without excess inventory or stockouts, thereby achieving coordination.
   - **conditions:** supplier defers all production until after receiving the manufacturer’s final order
   - **direction_confidence:** established
   - **source:** Cachon, GP.pdf

9. **`Interrelationships in Supply Chain Management` —[degrades]→ `Service Supply Chain Research Segments`**  ·  `Carter,_CR,_Rogers,_DS/CKU-0006`
   - **mechanism:** The lack of consideration of interrelationships among environmental, social, and economic factors in supply chain management research limits the development of comprehensive theories and frameworks. This omission prevents researchers from fully understanding the complex dynamics that influence supply chain sustainability, leading to fragmented insights and a lack of integration between different aspects of supply chain management. As a result, the research fails to provide a holistic view of sustainable supply chain practices, which degrades the overall quality and applicability of the research findings.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Carter, CR, Rogers, DS.pdf

10. **`Resource Dependence` —[causes]→ `Coordination`**  ·  `Carter,_CR,_Rogers,_DS/CKU-0048`
   - **mechanism:** When firms face uncertainty regarding key, external resources, they are more likely to increase vertical coordination to improve their economic sustainability. This is because resource dependence theory suggests that as dependence on resources rises, firms should attempt to increase vertical coordination to manage the risks and uncertainties associated with acquiring those resources. This is further supported by transaction cost economics, which indicates that firms are more likely to vertically integrate in the event of uncertainty to reduce transaction costs and mitigate the risks of opportunistic behavior.
   - **conditions:** uncertainty regarding key, external resources
   - **direction_confidence:** established
   - **source:** Carter, CR, Rogers, DS.pdf

11. **`annual tests of plans and capabilities` —[enables]→ `Coordination`**  ·  `Carter,_CR,_Rogers,_DS/CKU-0058`
   - **mechanism:** Annual tests of plans and capabilities enable improved coordination by allowing teams to identify potential trouble spots, sharpen employee skills, and ensure that response plans are effective and recovery is swift in the event of an emergency.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Carter, CR, Rogers, DS.pdf

12. **`Collaborative strength` —[enables]→ `Supply Risk Mitigation`**  ·  `Christopher,_M,_Peck,_H/CKU-0009`
   - **mechanism:** A high level of collaborative working across supply chains enables risk mitigation by facilitating the exchange of information between supply chain partners. This exchange reduces uncertainty and enhances visibility of upstream and downstream risk profiles, allowing for more effective identification and management of risks. Collaborative working also supports the creation of supply chain intelligence, which is essential for building resilience and reducing vulnerabilities.
   - **conditions:** across supply chains
   - **direction_confidence:** established
   - **source:** Christopher, M, Peck, H.pdf

13. **`Supply Chain Coordination` —[enables]→ `Information richness in carrying out delivery`**  ·  `Christopher,_M,_Peck,_H/CKU-0010`
   - **mechanism:** The creation of a supply chain community enables the exchange of information between members of that community by fostering collaborative working. This collaboration reduces uncertainty and enhances supply chain intelligence, which is defined as the process of using knowledge generated and shared by partners in the supply chain. The exchange of information is a key priority for supply chain risk reduction, as it increases visibility of upstream and downstream risk profiles and supports the identification of sources of risk and uncertainty at each node and link in the supply chain.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Christopher, M, Peck, H.pdf

14. **`Coordination` —[enables]→ `risk attitudes`**  ·  `Fleischmann,_B,_Meyr/CKU-0042`
   - **mechanism:** The passages suggest that additional effort is required to reduce the need for extensive communication between planning levels and to accelerate the planning process. This is achieved through explicit reactive anticipation, which allows the top level to simulate and estimate the base level's behavior in advance. However, the preference for scenarios (2.) and (3.) is still influenced by the use of top-down criteria that do not fully account for the base level's objectives. This implies that while additional effort can help streamline planning, it does not entirely eliminate the reliance on top-down decision-making, which may still be preferred due to its simplicity or the lack of integration between planning levels.
   - **conditions:** None
   - **direction_confidence:** speculative
   - **source:** Fleischmann, B, Meyr.pdf

15. **`Coordination` —[enables]→ `Make-to-stock system`**  ·  `Fleischmann,_B,_Meyr/CKU-0052`
   - **mechanism:** Collaborative team involvement enables the accuracy of production quantities and stock levels by integrating information from different functional units within a company, such as sales, production, and procurement. This collaboration allows for a more comprehensive understanding of demand, production capacity, and material supply, which are critical inputs for planning processes. By jointly estimating future demand and potential limits on production capacity or material supply, collaborative teams can ensure that the actual production quantities and stock levels are more accurately aligned with forecasted needs. This process is particularly important in Sales and Operations Planning, where the integration of diverse perspectives helps avoid misleading terms like "constrained demand forecast" and improves the overall accuracy of planning outcomes.
   - **conditions:** None
   - **direction_confidence:** established
   - **source:** Fleischmann, B, Meyr.pdf

### Epistemic (hedged) causal relations — full ECKU records (15 entered the prompt)

*The synthesizer received only the relation line + confidence for these; the **basis/mechanism and conditions below were NOT sent** — shown here for completeness.*

1. **`supplier performance monitoring` —[enables]→ `Coordination Contract`**  ·  confidence: **suggests**  ·  `Cachon,_GP/ECKU-0002`
   - **basis/mechanism** ⟨not sent⟩**:** The compliance regime determines the consequences for failing to adhere to a contract, which influences the kinds of contracts that can coordinate the supply chain. For example, forced compliance allows for a wider range of contracts that can coordinate the supply chain, while voluntary compliance may limit the effectiveness of certain contract types. The mechanism suggests that the enforceability of contract terms under a given compliance regime is critical for ensuring that the contract can align the incentives of the supply chain participants and achieve coordination.
   - **conditions** ⟨not sent⟩**:** when the compliance regime allows for enforceable terms and penalties
   - **source:** Cachon, GP.pdf

2. **`Price postponement` —[prevents]→ `Supply Chain Coordination`**  ·  confidence: **suggests**  ·  `Cachon,_GP/ECKU-0016`
   - **basis/mechanism** ⟨not sent⟩**:** Pay-to-delay contracts prevent supply chain coordination because minimum purchase agreements may lead to overproduction when a bad demand signal is observed. This overproduction can be suboptimal for the supply chain as it may result in excess inventory that is not aligned with actual demand. The mechanism suggests that the structure of pay-to-delay contracts, which includes minimum purchase agreements, creates misalignment between production levels and demand signals, thereby preventing full coordination of the supply chain.
   - **conditions** ⟨not sent⟩**:** when minimum purchase agreements may result in more production than is optimal given the information signal
   - **source:** Cachon, GP.pdf

3. **`Collaborative strength` —[causes]→ `Supply Risk Mitigation`**  ·  confidence: **supports**  ·  `Carter,_CR,_Rogers,_DS/ECKU-0027`
   - **basis/mechanism** ⟨not sent⟩**:** High levels of collaborative working among supply chain partners and within organizations enhance transparency, improve coordination, and facilitate the sharing of monitoring information and remediation expectations. This leads to the identification and management of potential risks before they escalate, thereby reducing the likelihood and impact of supply chain disruptions. Collaborative efforts also enable more effective contingency planning and the development of resilient supply chains, which contribute to risk mitigation.
   - **conditions** ⟨not sent⟩**:** within supply chain management and organizational sustainability contexts
   - **source:** Carter, CR, Rogers, DS.pdf

4. **`Coordination` —[enables]→ `transparency`**  ·  confidence: **suggests**  ·  `Carter,_CR,_Rogers,_DS/ECKU-0039`
   - **basis/mechanism** ⟨not sent⟩**:** Vertical coordination enables improved transparency by facilitating common auditing procedures and reducing contradictory audit requirements across multiple buyers. This allows for a single, effective supplier sustainability audit, which increases transparency and supplier sustainability while lowering transaction costs. Additionally, vertical coordination helps organizations structure supply chains in ways that enhance visibility and accountability, especially in the context of uncertainty and resource dependence.
   - **conditions** ⟨not sent⟩**:** under conditions of uncertainty and resource dependence
   - **source:** Carter, CR, Rogers, DS.pdf

5. **`Coordination` —[enables]→ `transparency`**  ·  confidence: **suggests**  ·  `Carter,_CR,_Rogers,_DS/ECKU-0040`
   - **basis/mechanism** ⟨not sent⟩**:** Horizontal coordination across networks can improve transparency by facilitating the sharing of monitoring information and reinforcing remediation expectations. For example, common auditing procedures adopted by an industry coalition can allow a single, effective supplier sustainability audit to be performed, which increases transparency and supplier sustainability while lowering transaction costs for both the supplier and the multiple buying organizations that might do business with that supplier.
   - **conditions** ⟨not sent⟩**:** across networks
   - **source:** Carter, CR, Rogers, DS.pdf

6. **`Service Outsourcing in Manufacturers’ Supply Channel` —[enables]→ `Supply Chain Coordination`**  ·  confidence: **suggests**  ·  `Choudhury,_TT/ECKU-0008`
   - **basis/mechanism** ⟨not sent⟩**:** Service outsourcing in manufacturers’ supply channel strategies enables service supply chain integration by allowing firms to leverage external resources and capabilities, thereby enhancing coordination and collaboration among various stakeholders in the service supply chain. This integration is further supported by the need to manage capacity, flexibility of resources, information flows, service performance, and cash flow management, which are critical aspects of service supply chains. The literature suggests that outsourcing can help firms align their service operations with broader supply chain strategies, leading to more efficient and effective service delivery.
   - **conditions** ⟨not sent⟩**:** in the context of service supply chain management
   - **source:** Choudhury, TT.pdf

7. **`Coordination` —[enables]→ `Supply Chain Robustness`**  ·  confidence: **suggests**  ·  `Christopher,_M,_Peck,_H/ECKU-0007`
   - **basis/mechanism** ⟨not sent⟩**:** Collaborative working in supply chains enables the exchange of information between members, which reduces uncertainty and enhances visibility of upstream and downstream risk profiles. This leads to the creation of supply chain intelligence, which helps identify sources of risk and uncertainty at each node and link in the supply chain. This intelligence contributes to the development of supply chain resilience by improving the visibility, agility, and adaptability of the network.
   - **conditions** ⟨not sent⟩**:** supply chain community enables information exchange
   - **source:** Christopher, M, Peck, H.pdf

8. **`Material and Resource Release Coordination` —[degrades]→ `SCOP concept performance`**  ·  confidence: **suggests**  ·  `Fleischmann,_B,_Meyr/ECKU-0023`
   - **basis/mechanism** ⟨not sent⟩**:** Material release and coordination issues can negatively impact the effectiveness of supply chain planning. These issues may arise due to the complexity of managing material flows, the need for synchronization between different supply chain members, and the challenges of aligning procurement, production, and distribution activities. The discussion in Chapter 12 highlights that these issues are often not sufficiently addressed by existing software modules, which can lead to inefficiencies in planning processes.
   - **conditions** ⟨not sent⟩**:** material release and coordination issues are discussed in Chapter 12
   - **source:** Fleischmann, B, Meyr.pdf

9. **`Intra-company collaboration` —[enables]→ `Forecasting`**  ·  confidence: **supports**  ·  `Fleischmann,_B,_Meyr/ECKU-0039`
   - **basis/mechanism** ⟨not sent⟩**:** Intra-company collaboration enables more accurate demand forecasts by integrating diverse sources of information, such as regional sales offices' customer insights and central headquarters' pricing strategies. This integration requires active collaboration between different functional units, ensuring that input data for planning processes is considered comprehensively. By combining these perspectives, forecasting teams can estimate future demand and potential production or material supply constraints more accurately, leading to improved forecast accuracy.
   - **conditions** ⟨not sent⟩**:** collaboration between different functional units (e.g., sales, production, procurement) and active sharing of information
   - **source:** Fleischmann, B, Meyr.pdf

10. **`Supply Chain Coordination` —[causes]→ `Cycle Stock`**  ·  confidence: **suggests**  ·  `Fleischmann,_B,_Meyr/ECKU-0051`
   - **basis/mechanism** ⟨not sent⟩**:** Synchronizing production lots and shipment quantities allows for better alignment between production schedules and transportation logistics, reducing the need for excess inventory to buffer against uncertainties. By aligning the timing and size of production batches with the frequency and capacity of shipment vehicles, the system can minimize the amount of inventory held in cycle stock, which is the stock required to meet demand between replenishments. This coordination reduces the bullwhip effect and ensures that inventory levels are more closely aligned with actual demand patterns.
   - **conditions** ⟨not sent⟩**:** when production and shipment frequencies are coordinated in mid-term planning
   - **source:** Fleischmann, B, Meyr.pdf

11. **`Coordination` —[enables]→ `Inventory Stockpiles`**  ·  confidence: **supports**  ·  `Fleischmann,_B,_Meyr/ECKU-0068`
   - **basis/mechanism** ⟨not sent⟩**:** Collaborative planning enables lower inventory levels by facilitating the exchange of information and guidelines between planning modules in all directions. This integration allows for better coordination of decisions across different levels of the supply chain, such as strategic planning setting frameworks for operational decisions, and feedback from lower levels influencing upper-level decisions. By aligning production, inventory, and transportation decisions more closely with actual demand and capacity constraints, collaborative planning reduces the need for excessive safety stocks and seasonal inventory buffers. This is supported by case studies showing reduced inventory levels as a major benefit of advanced planning system implementations.
   - **conditions** ⟨not sent⟩**:** in supply chain contexts where information is shared between planning modules
   - **source:** Fleischmann, B, Meyr.pdf

12. **`Inter-company collaboration` —[prevents]→ `Bullwhip Effect`**  ·  confidence: **supports**  ·  `Fleischmann,_B,_Meyr/ECKU-0081`
   - **basis/mechanism** ⟨not sent⟩**:** Inter-organizational collaboration, particularly through information sharing between legally separated companies, helps reduce the bullwhip effect by aligning demand forecasts and production capacities. This collaboration is supported by the discussion on the benefits of information sharing in reducing forecast inaccuracies and improving coordination. However, the effectiveness of this collaboration depends on long-term relations and trust, as demand forecasts must be shared carefully to ensure confidentiality. The CPFR initiative is an example of how such collaboration can be implemented effectively.
   - **conditions** ⟨not sent⟩**:** information sharing between legally separated companies, long-term relations and trust
   - **source:** Fleischmann, B, Meyr.pdf

13. **`Collaborative strength` —[enables]→ `Win-win situations in supply chain management`**  ·  confidence: **supports**  ·  `Gunasekaran,_A,_Patel,_C,_McGaughey,_RE/ECKU-0027`
   - **basis/mechanism** ⟨not sent⟩**:** The evaluation of partnerships based on criteria such as the level of assistance in mutual problem solving promotes and strengthens supplier partnerships. This leads to win-win partnerships, which in turn contribute to more efficient and thoroughly integrated supply chains. The mechanism is supported by the assertion that such partnerships emphasize direct, long-term association and encourage mutual planning and problem-solving efforts, which are essential for effective supply chain operations.
   - **conditions** ⟨not sent⟩**:** evaluation of partnerships in the context of supply chain integration
   - **source:** Gunasekaran, A, Patel, C, McGaughey, RE.pdf

14. **`Consignment Arrangement` —[causes]→ `Intra-company collaboration`**  ·  confidence: **suggests**  ·  `Lee,_H,_Whang,_S/ECKU-0010`
   - **basis/mechanism** ⟨not sent⟩**:** Consignment changes the inventory cost structure faced by site managers by having one manager pay only a portion of the holding cost, while the remaining cost is charged to another manager. This distortion in cost structure can influence inventory decisions and, in turn, impact inter or intrafirm coordination. The impact of consignment on coordination has received limited attention in inventory theory, as it is often viewed as a payment mode without operational implications. However, the present work highlights how consignment can affect coordination by altering cost structures and influencing decision-making among managers.
   - **conditions** ⟨not sent⟩**:** when consignment is used in multi-echelon supply chains
   - **source:** Lee, H, Whang, S.pdf

15. **`Resource Dependence` —[causes]→ `Interrelationships in Supply Chain Management`**  ·  confidence: **suggests**  ·  `Pournader,_M,_Kach,_A,_Talluri,_S/ECKU-0017`
   - **basis/mechanism** ⟨not sent⟩**:** Resource dependence between buyers and suppliers creates power dynamics that influence interorganizational relationships. This dependence can lead to structural arrangements and strategic interactions between buyers and suppliers, shaping the nature and stability of these relationships. Studies indicate that such dependencies can result in both risks and benefits, influencing how buyers and suppliers collaborate, negotiate, and manage risks together.
   - **conditions** ⟨not sent⟩**:** in the context of supply chain management
   - **source:** Pournader, M, Kach, A, Talluri, S.pdf

### Synthesis generated from this cluster

*(gemma4:31b, temperature 0. Prompt asks for a 3–5 sentence community report that names the theme, describes the causal structure, and preserves the epistemic register — confident language for CKUs, calibrated language for ECKUs.)*

> The central theme of this cluster is the mechanisms and drivers of coordination and collaboration within supply chain management. It is established that supply chain coordination is enabled by specific incentive-aligning agreements, such as buyback and revenue-sharing contracts, while being prevented by wholesale-price or sales-rebate contracts; furthermore, inter-company collaboration is known to reduce the bullwhip effect. Evidence supports the claim that collaborative strength enables supply risk mitigation and win-win situations, while it is suggested that coordination may enhance transparency, supply chain robustness, and inventory stockpiles. Additionally, it is proposed that resource dependence drives both general coordination and the complex interrelationships inherent in supply chain management.

