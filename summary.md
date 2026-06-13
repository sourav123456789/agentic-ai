why langchain?

1 - langchain does a lot of things for us internally which makes our life easier
while interacting with the LLM , so as a gen ai developer we focus on building our business logic

2 - switching between models is really easy , with just one line of code change.
   
    agent = create_agent(llm = ? , tools = ?)

3 - @tools annotation 

interacting with llms is nothing but making a rest call.
in that rest call we pass the json schema , where the tools are mentioned.

4 - message that we sent to LLM -> 
system_message , Human_message , Ai_message , tool_message

  message = [
         {
          "role" : "system",
           "content : ""
          },

          {
          "role" : "user/human",
           "content : ""
          }
    ]

5 - 