import os 
from math import log, pi 

import torch 
import torch.nn as nn 

#网格一：残差网络的构建 
#残差块定义
class ResidualBlock(nn.Module):
    def __init__(self, units, activation, **kwargs):
        super(ResidualBlock, self).__init__()
        self._units = units 
        self._activation = activation 

        self._layers = nn.ModuleList(
            [nn.Linear(units[i], units[i]) for i in range(len(units))]
        )

    def forward(self, inputs): 
        residual = inputs 
        for (i, h_i) in enumerate(self._layers): 
            inputs = self._activation(h_i(inputs))
        residual = residual + inputs 
        return residual 

#f的残差
#输入形状：[None, dims = 3] 
class Model_f_ResNet(nn.Module): 
    def __init__(self, input_size, layers, output_size): 
        super(Model_f_ResNet, self).__init__() 
        
        self._layers = layers 
        self._layer_in = nn.Linear(input_size, layers[0])
        self._residual_blocks = nn.ModuleList() 
        self._residual_blocks.append(self._layer_in) 

        for i in range(1, len(self._layers) - 1, 2): 
            self._residual_blocks.append(
                ResidualBlock(
                    units=self._layers[i : i+2], activation=self.activation, 
                    )
            )

        self._output_layer = nn.Linear(layers[-1], output_size)
        self._residual_blocks.append(self._output_layer) 
    
    def forward(self, inputs): 
        t, x, v = torch.split(inputs, [1, 1, 1], dim=-1) 
        # t = t / 0.1 
        # v = v / 10 
        output = torch.cat([t, x, v], dim=-1) 
        for block in self._residual_blocks:
            output = block(output)

        output = self.positive(output)
        return output 

    def activation(self, o): 
        return o * torch.sigmoid(o)
        #return torch.tanh(o)

    def positive(self, o): 
        return torch.log(1.0 + torch.exp(o))
        #return torch.exp(o)


#rho的残差
#输入形状：[None, dims = 2] 
class Model_rho_ResNet(nn.Module): 
    def __init__(self, input_size, layers, output_size): 
        super(Model_rho_ResNet, self).__init__() 
        
        self._layers = layers 
        self._layer_in = nn.Linear(input_size, layers[0])
        self._residual_blocks = nn.ModuleList() 
        self._residual_blocks.append(self._layer_in) 

        for i in range(1, len(self._layers) - 1, 2): 
            self._residual_blocks.append(
                ResidualBlock(
                    units=self._layers[i : i+2], activation=self.activation, 
                    )
            )

        self._output_layer = nn.Linear(layers[-1], output_size)
        self._residual_blocks.append(self._output_layer) 

    def forward(self, inputs): 
        t, x = torch.split(inputs, [1, 1], dim=-1) 
        # t = t / 0.1 
        output = torch.cat([t, x], dim=-1) 
        for block in self._residual_blocks:
            output = block(output)

        output = (
            log(1.5) * self.bdy_l(x) + log(0.625) * self.bdy_r(x) 
        ) + self.indicator(x) * output
        output = torch.exp(output)
        return output 

    def activation(self, o): 
        return o * torch.sigmoid(o)
        #return torch.tanh(o)

    def bdy_l(self, o):
        return 0.5 - o
    
    def bdy_r(self, o):
        return 0.5 + o
    
    def indicator(self, o): 
        return self.bdy_l(o) * self.bdy_r(o)
    
#u的残差
#输入形状：[None, dims = 2] 
class Model_u_ResNet(nn.Module): 
    def __init__(self, input_size, layers, output_size): 
        super(Model_u_ResNet, self).__init__() 
        
        self._layers = layers 
        self._layer_in = nn.Linear(input_size, layers[0])
        self._residual_blocks = nn.ModuleList() 
        self._residual_blocks.append(self._layer_in) 

        for i in range(1, len(self._layers) - 1, 2): 
            self._residual_blocks.append(
                ResidualBlock(
                    units=self._layers[i : i+2], activation=self.activation, 
                    )
            )

        self._output_layer = nn.Linear(layers[-1], output_size)
        self._residual_blocks.append(self._output_layer) 

    def forward(self, inputs): 
        t, x = torch.split(inputs, [1, 1], dim=-1) 
        # t = t / 0.1 
        output = torch.cat([t, x], dim=-1) 
        for block in self._residual_blocks:
            output = block(output)

        output = self.indicator(x) ** 0.5 * output
        return output 

    def activation(self, o): 
        return o * torch.sigmoid(o)
        #return torch.tanh(o)

    def bdy_l(self, o):
        return 0.5 - o
    
    def bdy_r(self, o):
        return 0.5 + o
    
    def indicator(self, o): 
        return self.bdy_l(o) * self.bdy_r(o)
    
#T的残差
#输入形状：[None, dims = 2] 
class Model_T_ResNet(nn.Module): 
    def __init__(self, input_size, layers, output_size): 
        super(Model_T_ResNet, self).__init__() 
        
        self._layers = layers 
        self._layer_in = nn.Linear(input_size, layers[0])
        self._residual_blocks = nn.ModuleList() 
        self._residual_blocks.append(self._layer_in) 

        for i in range(1, len(self._layers) - 1, 2): 
            self._residual_blocks.append(
                ResidualBlock(
                    units=self._layers[i : i+2], activation=self.activation, 
                    )
            )

        self._output_layer = nn.Linear(layers[-1], output_size)
        self._residual_blocks.append(self._output_layer) 

    def forward(self, inputs): 
        t, x = torch.split(inputs, [1, 1], dim=-1) 
        # t = t / 0.1 
        output = torch.cat([t, x], dim=-1) 
        for block in self._residual_blocks:
            output = block(output)

        output = (
            log(1.5) * self.bdy_l(x) + log(0.75) * self.bdy_r(x)
        ) + self.indicator(x) * output
        output = torch.exp(output)
        return output 

    def activation(self, o): 
        return o * torch.sigmoid(o)
        #return torch.tanh(o)

    def bdy_l(self, o):
        return 0.5 - o
    
    def bdy_r(self, o):
        return 0.5 + o
    
    def indicator(self, o): 
        return self.bdy_l(o) * self.bdy_r(o)
    
#网格二：全连接层网络的构建 
#输入形状: [None, dims = 3]
class Model_f_FCnet(nn.Module):
    def __init__(self, input_size, layers, output_size):
        super(Model_f_FCnet, self).__init__()

        self._layers = layers 
        self._layer_in = nn.Linear(input_size, layers[0]) 
        self._hidden_layers = nn.ModuleList(
            nn.Linear(layers[i], layers[i+1]) for i in range(len(layers) - 1)
        )
        self._output_layer = nn.Linear(layers[-1], output_size)

    def forward(self, inputs):
        t, x, v = torch.split(inputs, [1, 1, 1], dim=-1) 
        #规范化处理
        t = t / 0.1 
        v = v / 10 
        output = torch.cat([t, x, v], dim=-1) 
        output = self._layer_in(output)
        for i, h_i in enumerate(self._hidden_layers):
            output = self.activation(h_i(output))
        output = self._output_layer(output)
        output = self.positive(output)
        return output
    
    def activation(self, o): 
        return o * torch.sigmoid(o)
        
    def positive(self, o):
        return torch.log(1.0 + torch.exp(o))

#输入形状: [None, dims = 2]  
class Model_rho_FCnet(nn.Module):
    def __init__(self, input_size, layers, output_size):
        super(Model_rho_FCnet, self).__init__()

        self._layers = layers 
        self._layer_in = nn.Linear(input_size, layers[0]) 
        self._hidden_layers = nn.ModuleList(
            nn.Linear(layers[i], layers[i+1]) for i in range(len(layers) - 1)
        )
        self._output_layer = nn.Linear(layers[-1], output_size)

    def forward(self, inputs):
        t, x = torch.split(inputs, [1, 1], dim=-1) 
        #规范化处理
        t = t / 0.1 
        output = torch.cat([t, x], dim=-1) 
        output = self._layer_in(output)
        for i, h_i in enumerate(self._hidden_layers):
            output = self.activation(h_i(output))
        output = self._output_layer(output)
        output = (
            log(1.5) * self.bdy_l(x) + log(0.625) * self.bdy_r(x)
        ) + self.indicator(x) * output
        output = torch.exp(output)
        return output
    
    def activation(self, o): 
        return o * torch.sigmoid(o)
        
    def bdy_l(self, o):
        return 0.5 - o
    
    def bdy_r(self, o):
        return 0.5 + o
    
    def indicator(self, o): 
        return self.bdy_l(o) * self.bdy_r(o)

#输入形状: [None, dims = 2]  
class Model_u_FCnet(nn.Module):
    def __init__(self, input_size, layers, output_size):
        super(Model_u_FCnet, self).__init__()

        self._layers = layers 
        self._layer_in = nn.Linear(input_size, layers[0]) 
        self._hidden_layers = nn.ModuleList(
            nn.Linear(layers[i], layers[i+1]) for i in range(len(layers) - 1)
        )
        self._output_layer = nn.Linear(layers[-1], output_size)

    def forward(self, inputs):
        t, x = torch.split(inputs, [1, 1], dim=-1) 
        #规范化处理
        t = t / 0.1 
        output = torch.cat([t, x], dim=-1) 
        output = self._layer_in(output)
        for i, h_i in enumerate(self._hidden_layers):
            output = self.activation(h_i(output))
        output = self.indicator(x) ** 0.5 * self._output_layer(output)
        return output 
    
    def activation(self, o): 
        return o * torch.sigmoid(o) 
    
    def bdy_l(self, o):
        return 0.5 - o  
    
    def bdy_r(self, o):
        return 0.5 + o 
    
    def indicator(self, o): 
        return self.bdy_l(o) * self.bdy_r(o)
    
#输入形状: [None, dims = 2]  
class Model_T_FCnet(nn.Module):
    def __init__(self, input_size, layers, output_size):
        super(Model_T_FCnet, self).__init__()

        self._layers = layers 
        self._layer_in = nn.Linear(input_size, layers[0]) 
        self._hidden_layers = nn.ModuleList(
            nn.Linear(layers[i], layers[i+1]) for i in range(len(layers) - 1)
        )
        self._output_layer = nn.Linear(layers[-1], output_size)
    
    def forward(self, inputs):
        t, x = torch.split(inputs, [1, 1], dim=-1) 
        #规范化处理
        t = t / 0.1 
        output = torch.cat([t, x], dim=-1) 
        output = self._layer_in(output)
        for i, h_i in enumerate(self._hidden_layers):
            output = self.activation(h_i(output))
        output = (
            log(1.5) * self.bdy_l(x) + log(0.75) * self.bdy_r(x)
        ) + self.indicator(x) * self._output_layer(output)
        output = torch.exp(output)
        return output 
    
    def activation(self, o): 
        return o * torch.sigmoid(o) 
    
    def bdy_l(self, o):
        return 0.5 - o  
    
    def bdy_r(self, o):
        return 0.5 + o 
    
    def indicator(self, o): 
        return self.bdy_l(o) * self.bdy_r(o)

# other setting
def Xavier_initi(net):
    for m in net.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_normal_(m.weight.data)
            if m.bias is not None:
                m.bias.data.zero_()


def save_param(net, path):
    torch.save(net.state_dict(), path)


def load_param(net, path):
    if os.path.exists(path):
        net.load_state_dict(torch.load(path))
    else:
        print("File does not exist.")